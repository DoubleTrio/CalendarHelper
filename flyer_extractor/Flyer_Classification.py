# Train / test / run the flyer extractor.  Modified from the MNIST classification example (same structure:
# settings at the top, train_one_epoch + test per model, run a stage, print a results table, main).
#
#   python Flyer_Classification.py                       ==> trains all three models, tests them, prints the results
#   python Flyer_Classification.py train tagger          ==> retrains only some models (any of: det ocr tagger), needs results/ from a full run
#   python Flyer_Classification.py extract flyer.png     ==> reads a flyer with the trained models (needs results/*.pt)
#
# Set DATA_PATH below to the dataset folder (the one with annotations.jsonl and images/).

import os
import re
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from Flyer_DataLoader import (FlyerDataLoader, Charset, MAX_CHARS, OUTPUT_FIELDS, TAGS, assemble, cer, crop_line, crop_to_tensor,
                              geo_features, letterbox, mask_to_lines, order_lines, pad_crops, read_rgb)
from Flyer_Net import LineDetector, LineRecognizer, LineTagger

# SETTINGS
DATA_PATH = 'flyer_dataset'
RESULTS_DIR = 'results'
DET_SIZE = 768                       # flyers are shrunk to fit a 768x768 square for the detector
DET_SETTINGS = dict(epochs=40, lr=2e-3, batch=8)
OCR_SETTINGS = dict(epochs=40, lr=1.5e-3, batch=32)
TAGGER_SETTINGS = dict(epochs=60, lr=2e-3, batch=16)
LOG_INTERVAL = 20                    # print the training loss every 20 batches
SEED = 1
# junk filter used when reading a flyer: detections that do not look like real text are dropped
MIN_LINE_CONFIDENCE = 0.60          # average recognizer confidence over the characters it read
MIN_ALNUM_CHARS = 2                 # a line needs at least 2 letters/digits
MIN_ALNUM_RATIO = 0.60              # ... and most of its characters must be letters/digits
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


# =============================================================================================
# 1) LINE DETECTOR
# =============================================================================================
def det_loss(logits, target):
    # binary cross-entropy (text pixels weighted x3 since most pixels are background) + dice loss
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=torch.tensor(3.0, device=target.device))
    p = torch.sigmoid(logits)
    dice = 1 - (2 * (p * target).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)
    return bce + dice.mean()


def train_det_one_epoch(network, optimizer, scheduler, train_loader, epoch):
    network.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(DEVICE), target.to(DEVICE)
        optimizer.zero_grad()
        loss = det_loss(network(data), target)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if batch_idx % LOG_INTERVAL == 0:
            print('  Train Epoch: {} [{}/{} ({:.0f}%)] \t Loss = {:.6f}'.format(
                epoch, batch_idx * len(data), len(train_loader.dataset), 100. * batch_idx / len(train_loader), loss.item()))


def test_det(network, test_loader):
    network.eval()
    test_loss, inter, union = 0, 0, 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(DEVICE), target.to(DEVICE)
            logits = network(data)
            test_loss += det_loss(logits, target).item() * len(data)
            pred = (logits > 0).float()
            inter += (pred * target).sum().item()
            union += ((pred + target) > 0).sum().item()
    n = len(test_loader.dataset)
    test_loss /= n
    iou = 100. * inter / max(union, 1)
    print('  Test set: Avg. loss: {:.4f}, Text-pixel IoU: {:.2f}% ({} flyers)'.format(test_loss, iou, n))
    return test_loss, iou


def train_detector(data_loaders):
    print('=' * 70)
    print('Stage 1/3: text-line detector (U-Net)')
    torch.manual_seed(SEED)
    s = DET_SETTINGS
    model = LineDetector().to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=s['lr'], weight_decay=1e-4)
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, s['lr'], total_steps=s['epochs'] * len(data_loaders.det_train_loader))
    train_time = 0.0
    for epoch in range(1, s['epochs'] + 1):
        start = time.perf_counter()
        train_det_one_epoch(model, optimizer, scheduler, data_loaders.det_train_loader, epoch)
        train_time += time.perf_counter() - start        # time just the training, not eval
        test_det(model, data_loaders.det_test_loader)
    final_loss, final_iou = test_det(model, data_loaders.det_test_loader)
    torch.save(dict(state=model.state_dict(), size=DET_SIZE), os.path.join(RESULTS_DIR, 'det.pt'))
    print('  Training time: {:.1f} s'.format(train_time))
    return dict(name='Line detector (text-pixel IoU)', score='{:.2f} %'.format(final_iou), time=train_time)


# =============================================================================================
# 2) LINE RECOGNIZER
# =============================================================================================
ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)


def train_ocr_one_epoch(network, optimizer, scheduler, train_loader, epoch):
    network.train()
    for batch_idx, (data, lens, targets, target_lens, _) in enumerate(train_loader):
        optimizer.zero_grad()
        loss = ctc_loss(network(data.to(DEVICE)), targets, lens, target_lens)
        loss.backward()
        nn.utils.clip_grad_norm_(network.parameters(), 5.0)
        optimizer.step()
        scheduler.step()
        if batch_idx % LOG_INTERVAL == 0:
            print('  Train Epoch: {} [{}/{} ({:.0f}%)] \t Loss = {:.6f}'.format(
                epoch, batch_idx * len(data), len(train_loader.dataset), 100. * batch_idx / len(train_loader), loss.item()))


def test_ocr(network, test_loader, charset, show_examples=0):
    network.eval()
    test_loss, total_cer, correct, n = 0, 0.0, 0, 0
    shown = []
    with torch.no_grad():
        for data, lens, targets, target_lens, texts in test_loader:
            log_probs = network(data.to(DEVICE))
            test_loss += ctc_loss(log_probs, targets, lens, target_lens).item() * len(texts)
            pred = log_probs.argmax(-1).transpose(0, 1).cpu().tolist()
            for p, l, gt in zip(pred, lens.tolist(), texts):
                text = charset.decode_ctc(p[:l])
                total_cer += cer(text, gt)
                correct += text == gt
                n += 1
                if len(shown) < show_examples and text != gt:
                    shown.append((gt, text))
    test_loss /= n
    print('  Test set: Avg. loss: {:.4f}, Avg. character error rate: {:.2f}%, Lines read exactly right: {}/{} ({:.2f}%)'.format(
        test_loss, 100. * total_cer / n, correct, n, 100. * correct / n))
    for gt, text in shown:
        print('    e.g. wrong line:  truth = {!r}   read = {!r}'.format(gt, text))
    return test_loss, 100. * total_cer / n, 100. * correct / n


def train_recognizer(data_loaders):
    print('=' * 70)
    print('Stage 2/3: line recognizer (CNN + BiLSTM + CTC)')
    torch.manual_seed(SEED)
    s = OCR_SETTINGS
    cs = data_loaders.charset
    model = LineRecognizer(len(cs)).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=s['lr'], weight_decay=1e-4)
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, s['lr'], total_steps=s['epochs'] * len(data_loaders.ocr_train_loader))
    train_time = 0.0
    for epoch in range(1, s['epochs'] + 1):
        start = time.perf_counter()
        train_ocr_one_epoch(model, optimizer, scheduler, data_loaders.ocr_train_loader, epoch)
        train_time += time.perf_counter() - start
        test_ocr(model, data_loaders.ocr_test_loader, cs)
    final_loss, final_cer, final_exact = test_ocr(model, data_loaders.ocr_test_loader, cs, show_examples=5)
    torch.save(dict(state=model.state_dict(), n_chars=len(cs)), os.path.join(RESULTS_DIR, 'ocr.pt'))
    cs.save(os.path.join(RESULTS_DIR, 'charset.json'))
    print('  Training time: {:.1f} s'.format(train_time))
    return dict(name='Line recognizer (character error rate)', score='{:.2f} %'.format(final_cer), time=train_time)


# =============================================================================================
# 3) LINE TAGGER
# =============================================================================================
def train_tagger_one_epoch(network, optimizer, scheduler, train_loader, epoch):
    network.train()
    for batch_idx, (chars, geo, target) in enumerate(train_loader):
        chars, geo, target = chars.to(DEVICE), geo.to(DEVICE), target.to(DEVICE)
        optimizer.zero_grad()
        loss = F.cross_entropy(network(chars, geo).reshape(-1, len(TAGS)), target.reshape(-1), ignore_index=-100)
        loss.backward()
        nn.utils.clip_grad_norm_(network.parameters(), 5.0)
        optimizer.step()
        scheduler.step()
        if batch_idx % max(1, LOG_INTERVAL // 4) == 0:
            print('  Train Epoch: {} [{}/{} ({:.0f}%)] \t Loss = {:.6f}'.format(
                epoch, batch_idx * len(chars), len(train_loader.dataset), 100. * batch_idx / len(train_loader), loss.item()))


def test_tagger(network, test_dataset):
    # one flyer at a time: how many lines get the right tag, and how many flyers have all 5 fields exactly right
    network.eval()
    test_loss, correct, n_lines, flyers_ok = 0, 0, 0, 0
    with torch.no_grad():
        for i in range(len(test_dataset)):
            chars, geo, target, lines = test_dataset.get_sample(i)
            logits = network(chars[None].to(DEVICE), geo[None].to(DEVICE))[0].cpu()
            test_loss += F.cross_entropy(logits, target, reduction='sum').item()
            pred = logits.argmax(-1)
            correct += pred.eq(target).sum().item()
            n_lines += len(target)
            truth = assemble(lines, [TAGS[t] for t in target])
            guess = assemble(lines, [TAGS[t] for t in pred])
            flyers_ok += all(truth[k] == guess[k] for k in truth)
    test_loss /= n_lines
    n = len(test_dataset)
    print('  Test set: Avg. loss: {:.4f}, Line accuracy: {}/{} ({:.2f}%), Flyers with all 5 fields right: {}/{} ({:.2f}%)'.format(
        test_loss, correct, n_lines, 100. * correct / n_lines, flyers_ok, n, 100. * flyers_ok / n))
    return test_loss, 100. * correct / n_lines, 100. * flyers_ok / n


def train_tagger(data_loaders):
    print('=' * 70)
    print('Stage 3/3: line tagger (char-CNN + BiGRU)')
    torch.manual_seed(SEED)
    s = TAGGER_SETTINGS
    model = LineTagger(len(data_loaders.charset)).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=s['lr'], weight_decay=1e-4)
    scheduler = optim.lr_scheduler.OneCycleLR(optimizer, s['lr'], total_steps=s['epochs'] * len(data_loaders.tagger_train_loader))
    train_time = 0.0
    for epoch in range(1, s['epochs'] + 1):
        start = time.perf_counter()
        train_tagger_one_epoch(model, optimizer, scheduler, data_loaders.tagger_train_loader, epoch)
        train_time += time.perf_counter() - start
        test_tagger(model, data_loaders.tagger_test_dataset)
    final_loss, final_acc, final_flyers = test_tagger(model, data_loaders.tagger_test_dataset)
    torch.save(dict(state=model.state_dict(), n_chars=len(data_loaders.charset)), os.path.join(RESULTS_DIR, 'tagger.pt'))
    print('  Training time: {:.1f} s'.format(train_time))
    return dict(name='Line tagger (line accuracy)', score='{:.2f} %'.format(final_acc), time=train_time)


# =============================================================================================
# RECURRENCE (rules, not a neural net: "Every Tuesday", "Sundays", "first Thursday of every month", ...)
# =============================================================================================
_FULL = 'monday|tuesday|wednesday|thursday|friday|saturday|sunday'
_WD = r'(?:{}|mon|tues?|wed|thu(?:rs?)?|fri|sat|sun)'.format(_FULL)
RECURRENCE_RULES = [   # (pattern, frequency) ==> most specific patterns first
    (re.compile(r'\b(?:first|second|third|fourth|last|1st|2nd|3rd|4th)\s+{}\s+of\s+(?:every|each|the)\s+month'.format(_WD), re.I), 'monthly'),
    (re.compile(r'\bevery\s+other\s+{}\b|\bbi-?weekly\b|\bfortnightly\b|\bevery\s+other\s+week\b'.format(_WD), re.I), 'biweekly'),
    (re.compile(r'\b(?:every|each)\s+month\b|\bmonthly\b', re.I), 'monthly'),
    (re.compile(r'\b(?:every|each)\s+{}\b'.format(_WD), re.I), 'weekly'),
    (re.compile(r'\bweekly\b|\b(?:every|each)\s+(?:week|weekend)\b', re.I), 'weekly'),
    (re.compile(r'\bdaily\b|\b(?:every|each)\s+(?:day|night|morning|evening)\b', re.I), 'daily'),
    (re.compile(r'\b(?:{})s\b'.format(_FULL), re.I), 'weekly'),            # "Sundays", "Blue Note Tuesdays"
]
WEEKDAY_FINDER = re.compile(r'\b({})'.format(_FULL), re.I)


def extract_recurrence(date='', title='', description=''):
    # look in the date text first, then the title, then the description
    for source, text in (('date', date), ('title', title), ('description', description)):
        for pattern, frequency in RECURRENCE_RULES:
            m = pattern.search(text or '')
            if m:
                wd = WEEKDAY_FINDER.search(text)
                return dict(is_recurring=True, frequency=frequency, weekday=wd.group(1).capitalize() if wd else None,
                            evidence=m.group(0), source=source)
    return dict(is_recurring=False, frequency=None, weekday=None, evidence=None, source=None)


# =============================================================================================
# USING THE TRAINED MODELS ON A FLYER
# =============================================================================================
def looks_like_text(text, confidence):
    # artwork (webs, bats, ghosts...) gets read as symbols or single letters, usually with low confidence
    s = text.replace(' ', '')
    alnum = sum(ch.isalnum() for ch in s)
    return confidence >= MIN_LINE_CONFIDENCE and alnum >= MIN_ALNUM_CHARS and alnum / max(1, len(s)) >= MIN_ALNUM_RATIO


class FlyerExtractor:
    def __init__(self, results_dir=RESULTS_DIR):
        self.charset = Charset.load(os.path.join(results_dir, 'charset.json'))
        d = torch.load(os.path.join(results_dir, 'det.pt'), map_location=DEVICE)
        self.det_size = d['size']
        self.detector = LineDetector().to(DEVICE)
        self.detector.load_state_dict(d['state'])
        o = torch.load(os.path.join(results_dir, 'ocr.pt'), map_location=DEVICE)
        self.recognizer = LineRecognizer(o['n_chars']).to(DEVICE)
        self.recognizer.load_state_dict(o['state'])
        t = torch.load(os.path.join(results_dir, 'tagger.pt'), map_location=DEVICE)
        self.tagger = LineTagger(t['n_chars']).to(DEVICE)
        self.tagger.load_state_dict(t['state'])
        for m in (self.detector, self.recognizer, self.tagger):
            m.eval()

    @torch.no_grad()
    def __call__(self, path):
        img = read_rgb(path)
        H, W = img.shape[:2]
        # step 1: find the text lines
        canvas, s = letterbox(img, self.det_size)
        x = torch.from_numpy(canvas).permute(2, 0, 1).float().div(255).sub(0.5).div(0.5)[None].to(DEVICE)
        lines = mask_to_lines((self.detector(x)[0, 0] > 0).cpu().numpy(), s, (W, H))
        # step 2: read each line
        texts, confidences = [], []
        if lines:
            crops = [crop_to_tensor(crop_line(img, l['bbox'])) for l in lines]
            for k in range(0, len(crops), 32):
                batch, lens = pad_crops(crops[k:k + 32])
                best, idx = self.recognizer(batch.to(DEVICE)).exp().max(-1)       # (time steps, batch)
                best, idx = best.transpose(0, 1).cpu().tolist(), idx.transpose(0, 1).cpu().tolist()
                for probs, ids, l in zip(best, idx, lens.tolist()):
                    texts.append(self.charset.decode_ctc(ids[:l]))
                    chars_read = [p for p, i in zip(probs[:l], ids[:l]) if i != 0]   # skip the CTC blanks
                    confidences.append(sum(chars_read) / len(chars_read) if chars_read else 0.0)
        kept, dropped = [], []
        for l, t, conf in zip(lines, texts, confidences):
            if t.strip() and looks_like_text(t, conf):
                kept.append(dict(l, text=t))
            elif t.strip():
                dropped.append('{} (confidence {:.2f})'.format(t, conf))
        lines = order_lines(kept)
        if not lines:
            return dict(title='', date='', time='', location='', description='', recurrence=extract_recurrence(), lines=[], dropped=dropped)
        # step 3: tag each line using its text + where it sits on the flyer
        chars = torch.tensor([self.charset.encode_unk(l['text'], MAX_CHARS) for l in lines])[None].to(DEVICE)
        geo = torch.from_numpy(geo_features(lines, W, H))[None].to(DEVICE)
        tags = [TAGS[i] for i in self.tagger(chars, geo)[0].argmax(-1).tolist()]
        result = assemble(lines, tags)
        result['recurrence'] = extract_recurrence(result['date'], result['title'], result['description'])
        result['lines'] = [dict(text=l['text'], tag=t) for l, t in zip(lines, tags)]
        result['dropped'] = dropped
        return result


def print_extraction(path, result):
    print('-' * 70)
    print('Flyer:', path)
    print('  Dropped {} detections that did not look like text (low confidence or mostly symbols)'.format(len(result['dropped'])))
    print('  Lines kept ({}):'.format(len(result['lines'])))
    for l in result['lines']:
        print('    [{:<11s}] {}'.format(l['tag'], l['text']))
    print('  Title:       ', result['title'])
    print('  Date:        ', result['date'])
    print('  Time:        ', result['time'])
    print('  Location:    ', result['location'])
    print('  Description: ', result['description'] or '(none found)')
    r = result['recurrence']
    if r['is_recurring']:
        print('  Recurrence:   {} {} (matched {!r} in the {})'.format(r['frequency'], r['weekday'] or '', r['evidence'], r['source']))
    else:
        print('  Recurrence:   none')


# =============================================================================================
# TESTING THE WHOLE PIPELINE (detector -> recognizer -> tagger) ON THE TEST FLYERS
# =============================================================================================
def norm(s):
    return ' '.join(s.split())


def test_pipeline(data_loaders):
    print('=' * 70)
    print('End-to-end test on {} unseen flyers (detector -> recognizer -> tagger)'.format(len(data_loaders.test_recs)))
    extractor = FlyerExtractor()
    exact = {k: 0 for k in OUTPUT_FIELDS}
    errors = {k: 0.0 for k in OUTPUT_FIELDS}
    rec_correct = 0
    recs = data_loaders.test_recs
    for i, r in enumerate(recs):
        result = extractor(r['path'])
        marks = []
        for key, tag in OUTPUT_FIELDS.items():
            truth = norm(r['fields'][tag]['text'])
            guess = norm(result[key])
            exact[key] += guess == truth
            errors[key] += cer(guess, truth)
            marks.append('{}: {}'.format(key, 'OK' if guess == truth else 'WRONG'))
        truth_rec = bool(r['fields']['day']['normalized'].get('recurring', False))
        pred_rec = result['recurrence']['is_recurring'] and result['recurrence']['source'] == 'date'
        rec_correct += pred_rec == truth_rec
        print('  [{:>3}/{}] {}  {}'.format(i + 1, len(recs), os.path.basename(r['path']), '  '.join(marks)))
    n = len(recs)
    print('\n{:<14s}{:>20s}{:>22s}'.format('Field', 'Exact match (%)', 'Char error rate (%)'))
    print('-' * 56)
    for key in OUTPUT_FIELDS:
        print('{:<14s}{:>20.2f}{:>22.2f}'.format(key, 100. * exact[key] / n, 100. * errors[key] / n))
    print('{:<14s}{:>20.2f}'.format('recurrence', 100. * rec_correct / n), '  (right yes/no answer from the date text)')
    return extractor


def print_table(results):
    print('\n' + '=' * 70)
    print('{:<42s}{:>14s}{:>14s}'.format('Model', 'Test score', 'Train time (s)'))
    print('-' * 70)
    for r in results:
        print('{:<42s}{:>14s}{:>14.1f}'.format(r['name'], r['score'], r['time']))


def check_forward_pass(data_loaders):
    # first run an untrained forward pass of each model on one real batch and check the shapes
    print('Forward-pass check (untrained models, device = {})'.format(DEVICE))
    det = LineDetector().to(DEVICE).eval()
    data, target = next(iter(data_loaders.det_test_loader))
    with torch.no_grad():
        out = det(data.to(DEVICE))
    print('  Detector:   input {} -> output {} (expected [{}, 1, {}, {}])'.format(
        tuple(data.shape), tuple(out.shape), data.shape[0], DET_SIZE, DET_SIZE))
    print('              parameters:', sum(p.numel() for p in det.parameters()))

    ocr = LineRecognizer(len(data_loaders.charset)).to(DEVICE).eval()
    data, lens, targets, target_lens, texts = next(iter(data_loaders.ocr_test_loader))
    with torch.no_grad():
        out = ocr(data.to(DEVICE))
    print('  Recognizer: input {} -> output {} (time steps = width/4 = {}, characters + blank = {})'.format(
        tuple(data.shape), tuple(out.shape), data.shape[-1] // 4, len(data_loaders.charset) + 1))
    print('              parameters:', sum(p.numel() for p in ocr.parameters()))

    tagger = LineTagger(len(data_loaders.charset)).to(DEVICE).eval()
    chars, geo, tags, lines = data_loaders.tagger_test_dataset.get_sample(0)
    with torch.no_grad():
        out = tagger(chars[None].to(DEVICE), geo[None].to(DEVICE))
    print('  Tagger:     {} lines in the first test flyer -> output {} (expected [1, {}, {}])'.format(
        len(lines), tuple(out.shape), len(lines), len(TAGS)))
    print('              parameters:', sum(p.numel() for p in tagger.parameters()), '\n')


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'extract':
        extractor = FlyerExtractor()
        for path in sys.argv[2:]:
            print_extraction(path, extractor(path))
        return

    stages = sys.argv[2:] if len(sys.argv) > 1 and sys.argv[1] == 'train' and len(sys.argv) > 2 else ['det', 'ocr', 'tagger']
    os.makedirs(RESULTS_DIR, exist_ok=True)
    data_loaders = FlyerDataLoader(DATA_PATH, DET_SETTINGS['batch'], OCR_SETTINGS['batch'], TAGGER_SETTINGS['batch'], DET_SIZE)
    print('Training on {} flyers, testing on {} flyers, {} different characters'.format(
        len(data_loaders.train_recs), len(data_loaders.test_recs), len(data_loaders.charset)))

    check_forward_pass(data_loaders)

    trainers = dict(det=train_detector, ocr=train_recognizer, tagger=train_tagger)
    results = [trainers[s](data_loaders) for s in stages]
    print_table(results)

    extractor = test_pipeline(data_loaders)
    print('\nExample extractions:')
    for r in data_loaders.test_recs[:3]:
        print_extraction(r['path'], extractor(r['path']))


if __name__ == '__main__':
    main()


'''
VERSION ONE:
'''

# # Train / test / run the flyer extractor.  Modified from the MNIST classification example (same structure:
# # settings at the top, train_one_epoch + test per model, run a stage, print a results table, main).
# #
# #   python Flyer_Classification.py                       ==> trains all three models, tests them, prints the results
# #   python Flyer_Classification.py extract flyer.png     ==> reads a flyer with the trained models (needs results/*.pt)
# #
# # Set DATA_PATH below to the dataset folder (the one with annotations.jsonl and images/).

# import os
# import re
# import sys
# import time

# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import torch.optim as optim

# from Flyer_DataLoader import (FlyerDataLoader, Charset, MAX_CHARS, OUTPUT_FIELDS, TAGS, assemble, cer, crop_line, crop_to_tensor,
#                               geo_features, letterbox, mask_to_lines, order_lines, pad_crops, read_rgb)
# from Flyer_Net import LineDetector, LineRecognizer, LineTagger

# # SETTINGS
# DATA_PATH = './flyer_dataset'
# RESULTS_DIR = 'results'
# DET_SIZE = 768                       # flyers are shrunk to fit a 768x768 square for the detector
# DET_SETTINGS = dict(epochs=40, lr=2e-3, batch=8)
# OCR_SETTINGS = dict(epochs=40, lr=1.5e-3, batch=32)
# TAGGER_SETTINGS = dict(epochs=60, lr=2e-3, batch=16)
# LOG_INTERVAL = 20                    # print the training loss every 20 batches
# SEED = 1
# DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


# # =============================================================================================
# # 1) LINE DETECTOR
# # =============================================================================================
# def det_loss(logits, target):
#     # binary cross-entropy (text pixels weighted x3 since most pixels are background) + dice loss
#     bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=torch.tensor(3.0, device=target.device))
#     p = torch.sigmoid(logits)
#     dice = 1 - (2 * (p * target).sum((1, 2, 3)) + 1) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)
#     return bce + dice.mean()


# def train_det_one_epoch(network, optimizer, scheduler, train_loader, epoch):
#     network.train()
#     for batch_idx, (data, target) in enumerate(train_loader):
#         data, target = data.to(DEVICE), target.to(DEVICE)
#         optimizer.zero_grad()
#         loss = det_loss(network(data), target)
#         loss.backward()
#         optimizer.step()
#         scheduler.step()
#         if batch_idx % LOG_INTERVAL == 0:
#             print('  Train Epoch: {} [{}/{} ({:.0f}%)] \t Loss = {:.6f}'.format(
#                 epoch, batch_idx * len(data), len(train_loader.dataset), 100. * batch_idx / len(train_loader), loss.item()))


# def test_det(network, test_loader):
#     network.eval()
#     test_loss, inter, union = 0, 0, 0
#     with torch.no_grad():
#         for data, target in test_loader:
#             data, target = data.to(DEVICE), target.to(DEVICE)
#             logits = network(data)
#             test_loss += det_loss(logits, target).item() * len(data)
#             pred = (logits > 0).float()
#             inter += (pred * target).sum().item()
#             union += ((pred + target) > 0).sum().item()
#     n = len(test_loader.dataset)
#     test_loss /= n
#     iou = 100. * inter / max(union, 1)
#     print('  Test set: Avg. loss: {:.4f}, Text-pixel IoU: {:.2f}% ({} flyers)'.format(test_loss, iou, n))
#     return test_loss, iou


# def train_detector(data_loaders):
#     print('=' * 70)
#     print('Stage 1/3: text-line detector (U-Net)')
#     torch.manual_seed(SEED)
#     s = DET_SETTINGS
#     model = LineDetector().to(DEVICE)
#     optimizer = optim.AdamW(model.parameters(), lr=s['lr'], weight_decay=1e-4)
#     scheduler = optim.lr_scheduler.OneCycleLR(optimizer, s['lr'], total_steps=s['epochs'] * len(data_loaders.det_train_loader))
#     train_time = 0.0
#     for epoch in range(1, s['epochs'] + 1):
#         start = time.perf_counter()
#         train_det_one_epoch(model, optimizer, scheduler, data_loaders.det_train_loader, epoch)
#         train_time += time.perf_counter() - start        # time just the training, not eval
#         test_det(model, data_loaders.det_test_loader)
#     final_loss, final_iou = test_det(model, data_loaders.det_test_loader)
#     torch.save(dict(state=model.state_dict(), size=DET_SIZE), os.path.join(RESULTS_DIR, 'det.pt'))
#     print('  Training time: {:.1f} s'.format(train_time))
#     return dict(name='Line detector (text-pixel IoU)', score='{:.2f} %'.format(final_iou), time=train_time)


# # =============================================================================================
# # 2) LINE RECOGNIZER
# # =============================================================================================
# ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)


# def train_ocr_one_epoch(network, optimizer, scheduler, train_loader, epoch):
#     network.train()
#     for batch_idx, (data, lens, targets, target_lens, _) in enumerate(train_loader):
#         optimizer.zero_grad()
#         loss = ctc_loss(network(data.to(DEVICE)), targets, lens, target_lens)
#         loss.backward()
#         nn.utils.clip_grad_norm_(network.parameters(), 5.0)
#         optimizer.step()
#         scheduler.step()
#         if batch_idx % LOG_INTERVAL == 0:
#             print('  Train Epoch: {} [{}/{} ({:.0f}%)] \t Loss = {:.6f}'.format(
#                 epoch, batch_idx * len(data), len(train_loader.dataset), 100. * batch_idx / len(train_loader), loss.item()))


# def test_ocr(network, test_loader, charset, show_examples=0):
#     network.eval()
#     test_loss, total_cer, correct, n = 0, 0.0, 0, 0
#     shown = []
#     with torch.no_grad():
#         for data, lens, targets, target_lens, texts in test_loader:
#             log_probs = network(data.to(DEVICE))
#             test_loss += ctc_loss(log_probs, targets, lens, target_lens).item() * len(texts)
#             pred = log_probs.argmax(-1).transpose(0, 1).cpu().tolist()
#             for p, l, gt in zip(pred, lens.tolist(), texts):
#                 text = charset.decode_ctc(p[:l])
#                 total_cer += cer(text, gt)
#                 correct += text == gt
#                 n += 1
#                 if len(shown) < show_examples and text != gt:
#                     shown.append((gt, text))
#     test_loss /= n
#     print('  Test set: Avg. loss: {:.4f}, Avg. character error rate: {:.2f}%, Lines read exactly right: {}/{} ({:.2f}%)'.format(
#         test_loss, 100. * total_cer / n, correct, n, 100. * correct / n))
#     for gt, text in shown:
#         print('    e.g. wrong line:  truth = {!r}   read = {!r}'.format(gt, text))
#     return test_loss, 100. * total_cer / n, 100. * correct / n


# def train_recognizer(data_loaders):
#     print('=' * 70)
#     print('Stage 2/3: line recognizer (CNN + BiLSTM + CTC)')
#     torch.manual_seed(SEED)
#     s = OCR_SETTINGS
#     cs = data_loaders.charset
#     model = LineRecognizer(len(cs)).to(DEVICE)
#     optimizer = optim.AdamW(model.parameters(), lr=s['lr'], weight_decay=1e-4)
#     scheduler = optim.lr_scheduler.OneCycleLR(optimizer, s['lr'], total_steps=s['epochs'] * len(data_loaders.ocr_train_loader))
#     train_time = 0.0
#     for epoch in range(1, s['epochs'] + 1):
#         start = time.perf_counter()
#         train_ocr_one_epoch(model, optimizer, scheduler, data_loaders.ocr_train_loader, epoch)
#         train_time += time.perf_counter() - start
#         test_ocr(model, data_loaders.ocr_test_loader, cs)
#     final_loss, final_cer, final_exact = test_ocr(model, data_loaders.ocr_test_loader, cs, show_examples=5)
#     torch.save(dict(state=model.state_dict(), n_chars=len(cs)), os.path.join(RESULTS_DIR, 'ocr.pt'))
#     cs.save(os.path.join(RESULTS_DIR, 'charset.json'))
#     print('  Training time: {:.1f} s'.format(train_time))
#     return dict(name='Line recognizer (character error rate)', score='{:.2f} %'.format(final_cer), time=train_time)


# # =============================================================================================
# # 3) LINE TAGGER
# # =============================================================================================
# def train_tagger_one_epoch(network, optimizer, scheduler, train_loader, epoch):
#     network.train()
#     for batch_idx, (chars, geo, target) in enumerate(train_loader):
#         chars, geo, target = chars.to(DEVICE), geo.to(DEVICE), target.to(DEVICE)
#         optimizer.zero_grad()
#         loss = F.cross_entropy(network(chars, geo).reshape(-1, len(TAGS)), target.reshape(-1), ignore_index=-100)
#         loss.backward()
#         nn.utils.clip_grad_norm_(network.parameters(), 5.0)
#         optimizer.step()
#         scheduler.step()
#         if batch_idx % max(1, LOG_INTERVAL // 4) == 0:
#             print('  Train Epoch: {} [{}/{} ({:.0f}%)] \t Loss = {:.6f}'.format(
#                 epoch, batch_idx * len(chars), len(train_loader.dataset), 100. * batch_idx / len(train_loader), loss.item()))


# def test_tagger(network, test_dataset):
#     # one flyer at a time: how many lines get the right tag, and how many flyers have all 5 fields exactly right
#     network.eval()
#     test_loss, correct, n_lines, flyers_ok = 0, 0, 0, 0
#     with torch.no_grad():
#         for i in range(len(test_dataset)):
#             chars, geo, target, lines = test_dataset.get_sample(i)
#             logits = network(chars[None].to(DEVICE), geo[None].to(DEVICE))[0].cpu()
#             test_loss += F.cross_entropy(logits, target, reduction='sum').item()
#             pred = logits.argmax(-1)
#             correct += pred.eq(target).sum().item()
#             n_lines += len(target)
#             truth = assemble(lines, [TAGS[t] for t in target])
#             guess = assemble(lines, [TAGS[t] for t in pred])
#             flyers_ok += all(truth[k] == guess[k] for k in truth)
#     test_loss /= n_lines
#     n = len(test_dataset)
#     print('  Test set: Avg. loss: {:.4f}, Line accuracy: {}/{} ({:.2f}%), Flyers with all 5 fields right: {}/{} ({:.2f}%)'.format(
#         test_loss, correct, n_lines, 100. * correct / n_lines, flyers_ok, n, 100. * flyers_ok / n))
#     return test_loss, 100. * correct / n_lines, 100. * flyers_ok / n


# def train_tagger(data_loaders):
#     print('=' * 70)
#     print('Stage 3/3: line tagger (char-CNN + BiGRU)')
#     torch.manual_seed(SEED)
#     s = TAGGER_SETTINGS
#     model = LineTagger(len(data_loaders.charset)).to(DEVICE)
#     optimizer = optim.AdamW(model.parameters(), lr=s['lr'], weight_decay=1e-4)
#     scheduler = optim.lr_scheduler.OneCycleLR(optimizer, s['lr'], total_steps=s['epochs'] * len(data_loaders.tagger_train_loader))
#     train_time = 0.0
#     for epoch in range(1, s['epochs'] + 1):
#         start = time.perf_counter()
#         train_tagger_one_epoch(model, optimizer, scheduler, data_loaders.tagger_train_loader, epoch)
#         train_time += time.perf_counter() - start
#         test_tagger(model, data_loaders.tagger_test_dataset)
#     final_loss, final_acc, final_flyers = test_tagger(model, data_loaders.tagger_test_dataset)
#     torch.save(dict(state=model.state_dict(), n_chars=len(data_loaders.charset)), os.path.join(RESULTS_DIR, 'tagger.pt'))
#     print('  Training time: {:.1f} s'.format(train_time))
#     return dict(name='Line tagger (line accuracy)', score='{:.2f} %'.format(final_acc), time=train_time)


# # =============================================================================================
# # RECURRENCE (rules, not a neural net: "Every Tuesday", "Sundays", "first Thursday of every month", ...)
# # =============================================================================================
# _FULL = 'monday|tuesday|wednesday|thursday|friday|saturday|sunday'
# _WD = r'(?:{}|mon|tues?|wed|thu(?:rs?)?|fri|sat|sun)'.format(_FULL)
# RECURRENCE_RULES = [   # (pattern, frequency) ==> most specific patterns first
#     (re.compile(r'\b(?:first|second|third|fourth|last|1st|2nd|3rd|4th)\s+{}\s+of\s+(?:every|each|the)\s+month'.format(_WD), re.I), 'monthly'),
#     (re.compile(r'\bevery\s+other\s+{}\b|\bbi-?weekly\b|\bfortnightly\b|\bevery\s+other\s+week\b'.format(_WD), re.I), 'biweekly'),
#     (re.compile(r'\b(?:every|each)\s+month\b|\bmonthly\b', re.I), 'monthly'),
#     (re.compile(r'\b(?:every|each)\s+{}\b'.format(_WD), re.I), 'weekly'),
#     (re.compile(r'\bweekly\b|\b(?:every|each)\s+(?:week|weekend)\b', re.I), 'weekly'),
#     (re.compile(r'\bdaily\b|\b(?:every|each)\s+(?:day|night|morning|evening)\b', re.I), 'daily'),
#     (re.compile(r'\b(?:{})s\b'.format(_FULL), re.I), 'weekly'),            # "Sundays", "Blue Note Tuesdays"
# ]
# WEEKDAY_FINDER = re.compile(r'\b({})'.format(_FULL), re.I)


# def extract_recurrence(date='', title='', description=''):
#     # look in the date text first, then the title, then the description
#     for source, text in (('date', date), ('title', title), ('description', description)):
#         for pattern, frequency in RECURRENCE_RULES:
#             m = pattern.search(text or '')
#             if m:
#                 wd = WEEKDAY_FINDER.search(text)
#                 return dict(is_recurring=True, frequency=frequency, weekday=wd.group(1).capitalize() if wd else None,
#                             evidence=m.group(0), source=source)
#     return dict(is_recurring=False, frequency=None, weekday=None, evidence=None, source=None)


# # =============================================================================================
# # USING THE TRAINED MODELS ON A FLYER
# # =============================================================================================
# class FlyerExtractor:
#     def __init__(self, results_dir=RESULTS_DIR):
#         self.charset = Charset.load(os.path.join(results_dir, 'charset.json'))
#         d = torch.load(os.path.join(results_dir, 'det.pt'), map_location=DEVICE)
#         self.det_size = d['size']
#         self.detector = LineDetector().to(DEVICE)
#         self.detector.load_state_dict(d['state'])
#         o = torch.load(os.path.join(results_dir, 'ocr.pt'), map_location=DEVICE)
#         self.recognizer = LineRecognizer(o['n_chars']).to(DEVICE)
#         self.recognizer.load_state_dict(o['state'])
#         t = torch.load(os.path.join(results_dir, 'tagger.pt'), map_location=DEVICE)
#         self.tagger = LineTagger(t['n_chars']).to(DEVICE)
#         self.tagger.load_state_dict(t['state'])
#         for m in (self.detector, self.recognizer, self.tagger):
#             m.eval()

#     @torch.no_grad()
#     def __call__(self, path):
#         img = read_rgb(path)
#         H, W = img.shape[:2]
#         # step 1: find the text lines
#         canvas, s = letterbox(img, self.det_size)
#         x = torch.from_numpy(canvas).permute(2, 0, 1).float().div(255).sub(0.5).div(0.5)[None].to(DEVICE)
#         lines = mask_to_lines((self.detector(x)[0, 0] > 0).cpu().numpy(), s, (W, H))
#         # step 2: read each line
#         texts = []
#         if lines:
#             crops = [crop_to_tensor(crop_line(img, l['bbox'])) for l in lines]
#             for k in range(0, len(crops), 32):
#                 batch, lens = pad_crops(crops[k:k + 32])
#                 pred = self.recognizer(batch.to(DEVICE)).argmax(-1).transpose(0, 1).cpu().tolist()
#                 texts += [self.charset.decode_ctc(p[:l]) for p, l in zip(pred, lens.tolist())]
#         lines = order_lines([dict(l, text=t) for l, t in zip(lines, texts) if t.strip()])
#         if not lines:
#             return dict(title='', date='', time='', location='', description='', recurrence=extract_recurrence(), lines=[])
#         # step 3: tag each line using its text + where it sits on the flyer
#         chars = torch.tensor([self.charset.encode_unk(l['text'], MAX_CHARS) for l in lines])[None].to(DEVICE)
#         geo = torch.from_numpy(geo_features(lines, W, H))[None].to(DEVICE)
#         tags = [TAGS[i] for i in self.tagger(chars, geo)[0].argmax(-1).tolist()]
#         result = assemble(lines, tags)
#         result['recurrence'] = extract_recurrence(result['date'], result['title'], result['description'])
#         result['lines'] = [dict(text=l['text'], tag=t) for l, t in zip(lines, tags)]
#         return result


# def print_extraction(path, result):
#     print('-' * 70)
#     print('Flyer:', path)
#     print('  Lines found ({}):'.format(len(result['lines'])))
#     for l in result['lines']:
#         print('    [{:<11s}] {}'.format(l['tag'], l['text']))
#     print('  Title:       ', result['title'])
#     print('  Date:        ', result['date'])
#     print('  Time:        ', result['time'])
#     print('  Location:    ', result['location'])
#     print('  Description: ', result['description'] or '(none found)')
#     r = result['recurrence']
#     if r['is_recurring']:
#         print('  Recurrence:   {} {} (matched {!r} in the {})'.format(r['frequency'], r['weekday'] or '', r['evidence'], r['source']))
#     else:
#         print('  Recurrence:   none')


# # =============================================================================================
# # TESTING THE WHOLE PIPELINE (detector -> recognizer -> tagger) ON THE TEST FLYERS
# # =============================================================================================
# def norm(s):
#     return ' '.join(s.split())


# def test_pipeline(data_loaders):
#     print('=' * 70)
#     print('End-to-end test on {} unseen flyers (detector -> recognizer -> tagger)'.format(len(data_loaders.test_recs)))
#     extractor = FlyerExtractor()
#     exact = {k: 0 for k in OUTPUT_FIELDS}
#     errors = {k: 0.0 for k in OUTPUT_FIELDS}
#     rec_correct = 0
#     recs = data_loaders.test_recs
#     for i, r in enumerate(recs):
#         result = extractor(r['path'])
#         marks = []
#         for key, tag in OUTPUT_FIELDS.items():
#             truth = norm(r['fields'][tag]['text'])
#             guess = norm(result[key])
#             exact[key] += guess == truth
#             errors[key] += cer(guess, truth)
#             marks.append('{}: {}'.format(key, 'OK' if guess == truth else 'WRONG'))
#         truth_rec = bool(r['fields']['day']['normalized'].get('recurring', False))
#         pred_rec = result['recurrence']['is_recurring'] and result['recurrence']['source'] == 'date'
#         rec_correct += pred_rec == truth_rec
#         print('  [{:>3}/{}] {}  {}'.format(i + 1, len(recs), os.path.basename(r['path']), '  '.join(marks)))
#     n = len(recs)
#     print('\n{:<14s}{:>20s}{:>22s}'.format('Field', 'Exact match (%)', 'Char error rate (%)'))
#     print('-' * 56)
#     for key in OUTPUT_FIELDS:
#         print('{:<14s}{:>20.2f}{:>22.2f}'.format(key, 100. * exact[key] / n, 100. * errors[key] / n))
#     print('{:<14s}{:>20.2f}'.format('recurrence', 100. * rec_correct / n), '  (right yes/no answer from the date text)')
#     return extractor


# def print_table(results):
#     print('\n' + '=' * 70)
#     print('{:<42s}{:>14s}{:>14s}'.format('Model', 'Test score', 'Train time (s)'))
#     print('-' * 70)
#     for r in results:
#         print('{:<42s}{:>14s}{:>14.1f}'.format(r['name'], r['score'], r['time']))


# def check_forward_pass(data_loaders):
#     # first run an untrained forward pass of each model on one real batch and check the shapes
#     print('Forward-pass check (untrained models, device = {})'.format(DEVICE))
#     det = LineDetector().to(DEVICE).eval()
#     data, target = next(iter(data_loaders.det_test_loader))
#     with torch.no_grad():
#         out = det(data.to(DEVICE))
#     print('  Detector:   input {} -> output {} (expected [{}, 1, {}, {}])'.format(
#         tuple(data.shape), tuple(out.shape), data.shape[0], DET_SIZE, DET_SIZE))
#     print('              parameters:', sum(p.numel() for p in det.parameters()))

#     ocr = LineRecognizer(len(data_loaders.charset)).to(DEVICE).eval()
#     data, lens, targets, target_lens, texts = next(iter(data_loaders.ocr_test_loader))
#     with torch.no_grad():
#         out = ocr(data.to(DEVICE))
#     print('  Recognizer: input {} -> output {} (time steps = width/4 = {}, characters + blank = {})'.format(
#         tuple(data.shape), tuple(out.shape), data.shape[-1] // 4, len(data_loaders.charset) + 1))
#     print('              parameters:', sum(p.numel() for p in ocr.parameters()))

#     tagger = LineTagger(len(data_loaders.charset)).to(DEVICE).eval()
#     chars, geo, tags, lines = data_loaders.tagger_test_dataset.get_sample(0)
#     with torch.no_grad():
#         out = tagger(chars[None].to(DEVICE), geo[None].to(DEVICE))
#     print('  Tagger:     {} lines in the first test flyer -> output {} (expected [1, {}, {}])'.format(
#         len(lines), tuple(out.shape), len(lines), len(TAGS)))
#     print('              parameters:', sum(p.numel() for p in tagger.parameters()), '\n')


# def main():
#     if len(sys.argv) > 1 and sys.argv[1] == 'extract':
#         extractor = FlyerExtractor()
#         for path in sys.argv[2:]:
#             print_extraction(path, extractor(path))
#         return

#     os.makedirs(RESULTS_DIR, exist_ok=True)
#     data_loaders = FlyerDataLoader(DATA_PATH, DET_SETTINGS['batch'], OCR_SETTINGS['batch'], TAGGER_SETTINGS['batch'], DET_SIZE)
#     print('Training on {} flyers, testing on {} flyers, {} different characters'.format(
#         len(data_loaders.train_recs), len(data_loaders.test_recs), len(data_loaders.charset)))

#     check_forward_pass(data_loaders)

#     results = [train_detector(data_loaders), train_recognizer(data_loaders), train_tagger(data_loaders)]
#     print_table(results)

#     extractor = test_pipeline(data_loaders)
#     print('\nExample extractions:')
#     for r in data_loaders.test_recs[:3]:
#         print_extraction(r['path'], extractor(r['path']))


# if __name__ == '__main__':
#     main()
