# Data loading for the flyer extractor (same role as MNIST_DataLoader.py).
# Everything that touches the dataset lives here: reading annotations, building the training targets for
# the three models, and one FlyerDataLoader class that exposes a train_loader / test_loader for each model.
#
# DATA FOLDER: the folder made by the flyer generator, containing annotations.jsonl and images/
# NOTE: no warped/photographed flyers => the line grouping assumes un-warped boxes.

import json
import math
import os
import random
from functools import lru_cache

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

# tags the tagger can give to a line (the 5 we care about + 2 "distractor" kinds of text)
TAGS = ['title', 'description', 'location', 'day', 'time', 'contact', 'other']
TAG_ID = {t: i for i, t in enumerate(TAGS)}
# output name -> tag name (the dataset calls the date field 'day')
OUTPUT_FIELDS = {'title': 'title', 'date': 'day', 'time': 'time', 'location': 'location', 'description': 'description'}

GEO_DIM = 12           # number of position/size features given to the tagger for each line
MAX_CHARS = 96         # tagger only looks at the first 96 characters of a line
IMG_H = 48             # every line crop is resized to this height before the recognizer
MAX_W = 1600           # ... and to at most this width
MASK_VSHRINK = 0.7     # detector target = middle 70% of the line height (keeps stacked lines apart)
MASK_HSHRINK = 0.10    # ... trimmed by 10% of the line height on each side (keeps "date | time" apart)
NUM_WORKERS = 2        # set to 0 if the DataLoader workers give you trouble (e.g. on Windows)


# ----------------------------------------------------------------------------- reading the dataset
def load_records(root, split=None):
    recs = []
    with open(os.path.join(root, 'annotations.jsonl'), encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if split and r['split'] != split:
                continue
            r['path'] = os.path.join(root, r['image'])
            recs.append(r)
    return recs


def read_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


read_cached = lru_cache(maxsize=32)(read_rgb)   # the OCR loader reads many lines from the same image


def group_lines(words):
    # the dataset stores words; a line is a run of same-label words at the same height
    # ==> returns [{label, text, bbox}]
    lines, cur = [], None
    for w in words:
        x0, y0, x1, y1 = w['bbox']
        h = max(1, y1 - y0)
        if cur and cur['label'] == w['label'] and abs(y0 - cur['y0']) < 0.3 * h and x0 >= cur['lastx0'] - 1:
            cur['words'].append(w['text'])
            cur['bbox'] = [min(cur['bbox'][0], x0), min(cur['bbox'][1], y0), max(cur['bbox'][2], x1), max(cur['bbox'][3], y1)]
            cur['lastx0'] = x0
        else:
            if cur:
                lines.append(cur)
            cur = dict(label=w['label'], words=[w['text']], bbox=[x0, y0, x1, y1], y0=y0, lastx0=x0)
    if cur:
        lines.append(cur)
    return [dict(label=c['label'], text=' '.join(c['words']), bbox=c['bbox']) for c in lines]


def order_lines(lines):
    # reading order: top to bottom, left to right inside a row
    ls = sorted(lines, key=lambda l: (l['bbox'][1] + l['bbox'][3]) / 2)
    rows, out = [], []
    for l in ls:
        cy, h = (l['bbox'][1] + l['bbox'][3]) / 2, l['bbox'][3] - l['bbox'][1]
        if rows and abs(cy - rows[-1][0]) < 0.4 * h:
            rows[-1][1].append(l)
        else:
            rows.append([cy, [l]])
    for _, r in rows:
        out += sorted(r, key=lambda l: l['bbox'][0])
    return out


# ----------------------------------------------------------------------------- helpers for each model
def letterbox(img, size, factor=1.0):
    # resize so the long side = size*factor and paste in the top-left of a size x size canvas
    h, w = img.shape[:2]
    s = size * factor / max(h, w)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    border = np.concatenate([r[0], r[-1], r[:, 0], r[:, -1]], 0)
    out = np.empty((size, size, 3), np.uint8)
    out[:] = np.median(border, 0).astype(np.uint8)
    out[:nh, :nw] = r
    return out, s


def build_det_mask(lines, s, size):
    # detector target: 1 inside (a slightly shrunk version of) every text line, 0 elsewhere
    m = np.zeros((size, size), np.uint8)
    for l in lines:
        x0, y0, x1, y1 = [v * s for v in l['bbox']]
        h = y1 - y0
        cy = (y0 + y1) / 2
        hh = max(h * MASK_VSHRINK / 2, 1.0)
        cv2.rectangle(m, (int(round(x0 + MASK_HSHRINK * h)), int(round(cy - hh))),
                      (int(round(x1 - MASK_HSHRINK * h)), int(round(cy + hh))), 1, -1)
    return m


def mask_to_lines(binary, s, orig_wh, min_area=12):
    # detector output -> one box per connected blob, back in original image coordinates
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=4)
    W, H = orig_wh
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area or h < 2 or w < 3:
            continue
        cy, hh = y + h / 2, h / MASK_VSHRINK / 2
        pad = MASK_HSHRINK * (2 * hh)
        box = [(x - pad) / s, (cy - hh) / s, (x + w + pad) / s, (cy + hh) / s]
        out.append(dict(bbox=[max(0, box[0]), max(0, box[1]), min(W, box[2]), min(H, box[3])]))
    return out


def crop_line(img, bbox, vpad=0.25, hpad=0.35):
    H, W = img.shape[:2]
    x0, y0, x1, y1 = bbox
    h = y1 - y0
    x0, x1 = int(max(0, x0 - hpad * h)), int(min(W, x1 + hpad * h))
    y0, y1 = int(max(0, y0 - vpad * h)), int(min(H, y1 + vpad * h))
    return img[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)]


def crop_to_tensor(crop):
    # line crop -> (3, 48, W) tensor, W a multiple of 4 (the recognizer shrinks the width by 4)
    h, w = crop.shape[:2]
    nw = int(min(MAX_W, max(16, round(w * IMG_H / max(h, 1)))))
    nw += (-nw) % 4
    arr = cv2.resize(crop, (nw, IMG_H), interpolation=cv2.INTER_AREA if h > IMG_H else cv2.INTER_LINEAR)
    return torch.from_numpy(arr).permute(2, 0, 1).float().div(255).sub(0.5).div(0.5)


def pad_crops(tensors):
    # stack crops of different widths into one batch (padding on the right)
    W = max(t.shape[-1] for t in tensors)
    x = torch.zeros(len(tensors), 3, IMG_H, W)
    for i, t in enumerate(tensors):
        x[i, :, :, :t.shape[-1]] = t
    return x, torch.tensor([t.shape[-1] // 4 for t in tensors])


def geo_features(lines, W, H):
    # size/position of each line (lines must already be in reading order) ==> (n, GEO_DIM)
    u = math.sqrt(W * H)
    n = len(lines)
    hs = np.array([l['bbox'][3] - l['bbox'][1] for l in lines], float)
    mh, med = hs.max(), np.median(hs)
    feats = []
    for i, l in enumerate(lines):
        x0, y0, x1, y1 = l['bbox']
        feats.append([(x0 + x1) / 2 / W, (y0 + y1) / 2 / H, x0 / W, x1 / W, y0 / H, (x1 - x0) / W, hs[i] / u * 10,
                      hs[i] / mh, hs[i] / med / 2, i / max(1, n - 1), n / 30, float(W > H)])
    return np.array(feats, np.float32)


def assemble(lines, tags):
    # join the lines of each tag (already in reading order) into the 5 output strings
    return {key: ' '.join(l['text'] for l, t in zip(lines, tags) if t == tag).strip()
            for key, tag in OUTPUT_FIELDS.items()}


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(pred, gt):
    # character error rate = edit distance / length of the ground truth
    return edit_distance(pred, gt) / max(1, len(gt))


def color_aug(img):
    # cheap augmentations so a small dataset goes further
    if random.random() < 0.8:
        img = img[..., random.sample(range(3), 3)]      # random channel permutation = free palette diversity
    if random.random() < 0.25:
        img = 255 - img                                  # flip light-on-dark / dark-on-light
    img = np.clip(img.astype(np.float32) * random.uniform(0.75, 1.25) + random.uniform(-25, 25), 0, 255).astype(np.uint8)
    if random.random() < 0.2:
        img = cv2.GaussianBlur(img, (0, 0), random.uniform(0.3, 0.9))
    if random.random() < 0.25:
        noise = np.random.normal(0, random.uniform(2, 7), img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img)


class Charset:
    # character <-> index (0 is reserved for the CTC blank / padding)
    def __init__(self, chars):
        self.chars = list(chars)
        self.idx = {c: i + 1 for i, c in enumerate(self.chars)}

    @classmethod
    def from_records(cls, recs):
        s = {' '}
        for r in recs:
            for w in r['words']:
                s.update(w['text'])
        return cls(sorted(s))

    def __len__(self):
        return len(self.chars)

    def encode(self, text):                       # for the recognizer
        return [self.idx[c] for c in text if c in self.idx]

    def encode_unk(self, text, maxlen):           # for the tagger: unknown chars -> len+1, padded with 0
        ids = [self.idx.get(c, len(self.chars) + 1) for c in text[:maxlen]]
        return ids + [0] * (maxlen - len(ids))

    def decode_ctc(self, ids):                    # collapse repeats, drop blanks
        out, prev = [], 0
        for i in ids:
            if i != prev and i != 0:
                out.append(self.chars[i - 1])
            prev = i
        return ''.join(out)

    def save(self, path):
        json.dump(self.chars, open(path, 'w', encoding='utf-8'), ensure_ascii=False)

    @classmethod
    def load(cls, path):
        return cls(json.load(open(path, encoding='utf-8')))


# ----------------------------------------------------------------------------- datasets
class DetDS(Dataset):
    # whole flyer -> (image, mask of text lines)
    def __init__(self, recs, size, train):
        self.recs, self.size, self.train = recs, size, train

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        r = self.recs[i]
        img, lines = read_rgb(r['path']), group_lines(r['words'])
        x, s = letterbox(img, self.size, random.uniform(0.7, 1.0) if self.train else 1.0)
        mask = build_det_mask(lines, s, self.size)
        if self.train:
            x = color_aug(x)
        x = torch.from_numpy(x).permute(2, 0, 1).float().div(255).sub(0.5).div(0.5)
        return x, torch.from_numpy(mask).float()[None]


class LineDS(Dataset):
    # one text line -> (crop tensor, character ids, text)
    def __init__(self, recs, charset, train):
        self.cs, self.train = charset, train
        self.items = [(r['path'], l['bbox'], l['text']) for r in recs for l in group_lines(r['words'])]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, bb, text = self.items[i]
        img = read_cached(path)
        if self.train:    # imitate an imperfect detector: random padding and small shifts
            h = bb[3] - bb[1]
            jit = lambda: random.uniform(-0.04, 0.04) * h
            bb = [bb[0] + jit(), bb[1] + jit(), bb[2] + jit(), bb[3] + jit()]
            crop = color_aug(crop_line(img, bb, random.uniform(0.1, 0.45), random.uniform(0.1, 0.6)))
        else:
            crop = crop_line(img, bb)
        return crop_to_tensor(crop), self.cs.encode(text), text


def collate_lines(batch):
    x, lens = pad_crops([t for t, _, _ in batch])
    targets = [torch.tensor(e, dtype=torch.long) for _, e, _ in batch]
    return x, lens, torch.cat(targets), torch.tensor([len(t) for t in targets]), [t for _, _, t in batch]


JUNK_CHARS = '·—|/#+•&~*<>=_NTVIlKXYAZ0123456789'


def make_junk_lines(W, H):
    # fake "lines" like the ones the detector finds on artwork (random symbols/letters at random places), tagged 'other'
    out = []
    for _ in range(random.randint(1, 30)):
        n = random.randint(1, 5)
        h = random.uniform(0.01, 0.1) * H
        w = h * 0.7 * n * random.uniform(0.6, 1.4)
        x0, y0 = random.uniform(0, max(1, W - w)), random.uniform(0, max(1, H - h))
        out.append(dict(label='other', text=''.join(random.choice(JUNK_CHARS) for _ in range(n)), bbox=[x0, y0, x0 + w, y0 + h]))
    return out


class TaggerDS(Dataset):
    # one flyer -> (chars of every line, geometry of every line, tag of every line)
    def __init__(self, recs, charset, train):
        self.recs, self.cs, self.train = recs, charset, train

    def __len__(self):
        return len(self.recs)

    def get_sample(self, i):
        r = self.recs[i]
        lines = group_lines(r['words'])
        if self.train and random.random() < 0.7:
            lines = lines + make_junk_lines(r['width'], r['height'])   # so the tagger learns to ignore detector junk
        lines = order_lines(lines)
        geo = geo_features(lines, r['width'], r['height'])
        texts = [l['text'] for l in lines]
        if self.train:    # imitate OCR mistakes + a little detector jitter
            def noisy(t):
                o = []
                for c in t:
                    p = random.random()
                    if p < 0.015:
                        continue
                    o.append(random.choice(self.cs.chars) if p < 0.03 else c)
                return ''.join(o) or t
            texts = [noisy(t) for t in texts]
            geo = geo + np.random.normal(0, 0.004, geo.shape).astype(np.float32)
        chars = torch.tensor([self.cs.encode_unk(t, MAX_CHARS) for t in texts])
        tags = torch.tensor([TAG_ID[l['label']] for l in lines])
        return chars, torch.from_numpy(geo), tags, lines

    def __getitem__(self, i):
        return self.get_sample(i)[:3]


def collate_flyers(batch):
    L, n = max(c.shape[0] for c, _, _ in batch), len(batch)
    chars = torch.zeros(n, L, MAX_CHARS, dtype=torch.long)
    geo = torch.zeros(n, L, GEO_DIM)
    y = torch.full((n, L), -100, dtype=torch.long)       # -100 = padding, ignored by the loss
    for i, (c, g, t) in enumerate(batch):
        chars[i, :len(c)], geo[i, :len(c)], y[i, :len(c)] = c, g, t
    return chars, geo, y


# ----------------------------------------------------------------------------- the one class main() uses
class FlyerDataLoader:
    def __init__(self, data_path, batch_size_det=8, batch_size_ocr=32, batch_size_tagger=16, det_size=768):
        # train on the train+val flyers, test on the test flyers (no model selection on the test set)
        self.train_recs = load_records(data_path, 'train') + load_records(data_path, 'val')
        self.test_recs = load_records(data_path, 'test')
        self.charset = Charset.from_records(self.train_recs + self.test_recs)
        self.det_size = det_size

        # 1) text-line detector: whole flyer -> line mask
        self.det_train_loader = DataLoader(DetDS(self.train_recs, det_size, True), batch_size_det, shuffle=True,
                                           num_workers=NUM_WORKERS, drop_last=True)
        self.det_test_loader = DataLoader(DetDS(self.test_recs, det_size, False), batch_size_det, shuffle=False,
                                          num_workers=NUM_WORKERS)
        # 2) recognizer: one text line crop -> its characters
        self.ocr_train_loader = DataLoader(LineDS(self.train_recs, self.charset, True), batch_size_ocr, shuffle=True,
                                           num_workers=NUM_WORKERS, collate_fn=collate_lines, drop_last=True)
        self.ocr_test_loader = DataLoader(LineDS(self.test_recs, self.charset, False), batch_size_ocr, shuffle=False,
                                          num_workers=NUM_WORKERS, collate_fn=collate_lines)
        # 3) tagger: all lines of a flyer -> a tag for each line
        self.tagger_train_loader = DataLoader(TaggerDS(self.train_recs, self.charset, True), batch_size_tagger, shuffle=True,
                                              collate_fn=collate_flyers)
        self.tagger_test_dataset = TaggerDS(self.test_recs, self.charset, False)   # tested one flyer at a time


def main_test_DataLoader():
    # quick look at what each loader gives (like main_test_DataLoader in the MNIST project)
    import sys
    data_path = sys.argv[1] if len(sys.argv) > 1 else 'flyer_dataset'
    loaders = FlyerDataLoader(data_path)
    print('train flyers:', len(loaders.train_recs), ' test flyers:', len(loaders.test_recs), ' charset size:', len(loaders.charset))
    x, y = next(iter(loaders.det_train_loader))
    print('detector batch: images', tuple(x.shape), ' masks', tuple(y.shape))
    x, lens, tg, tl, texts = next(iter(loaders.ocr_train_loader))
    print('recognizer batch: crops', tuple(x.shape), ' example line:', repr(texts[0]))
    c, g, y = next(iter(loaders.tagger_train_loader))
    print('tagger batch: chars', tuple(c.shape), ' geometry', tuple(g.shape), ' tags', tuple(y.shape))


if __name__ == '__main__':
    main_test_DataLoader()



'''
VERSION ONE: 
'''

# # Data loading for the flyer extractor (same role as MNIST_DataLoader.py).
# # Everything that touches the dataset lives here: reading annotations, building the training targets for
# # the three models, and one FlyerDataLoader class that exposes a train_loader / test_loader for each model.
# #
# # DATA FOLDER: the folder made by the flyer generator, containing annotations.jsonl and images/
# # NOTE: no warped/photographed flyers-- the line grouping assumes un-warped boxes.

# import json
# import math
# import os
# import random
# from functools import lru_cache

# import cv2
# import numpy as np
# import torch
# from torch.utils.data import DataLoader, Dataset

# # tags the tagger can give to a line (the 5 we care about + 2 "distractor" kinds of text)
# TAGS = ['title', 'description', 'location', 'day', 'time', 'contact', 'other']
# TAG_ID = {t: i for i, t in enumerate(TAGS)}
# # output name -> tag name (the dataset calls the date field 'day')
# OUTPUT_FIELDS = {'title': 'title', 'date': 'day', 'time': 'time', 'location': 'location', 'description': 'description'}

# GEO_DIM = 12           # number of position/size features given to the tagger for each line
# MAX_CHARS = 96         # tagger only looks at the first 96 characters of a line
# IMG_H = 48             # every line crop is resized to this height before the recognizer
# MAX_W = 1600           # ... and to at most this width
# MASK_VSHRINK = 0.7     # detector target = middle 70% of the line height (keeps stacked lines apart)
# MASK_HSHRINK = 0.10    # ... trimmed by 10% of the line height on each side (keeps "date | time" apart)
# NUM_WORKERS = 2        # set to 0 if the DataLoader workers give you trouble (e.g. on Windows)


# # ----------------------------------------------------------------------------- reading the dataset
# def load_records(root, split=None):
#     recs = []
#     with open(os.path.join(root, 'annotations.jsonl'), encoding='utf-8') as f:
#         for line in f:
#             r = json.loads(line)
#             if split and r['split'] != split:
#                 continue
#             r['path'] = os.path.join(root, r['image'])
#             recs.append(r)
#     return recs


# def read_rgb(path):
#     img = cv2.imread(path, cv2.IMREAD_COLOR)
#     return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# read_cached = lru_cache(maxsize=32)(read_rgb)   # the OCR loader reads many lines from the same image


# def group_lines(words):
#     # the dataset stores words; a line is a run of same-label words at the same height
#     # ==> returns [{label, text, bbox}]
#     lines, cur = [], None
#     for w in words:
#         x0, y0, x1, y1 = w['bbox']
#         h = max(1, y1 - y0)
#         if cur and cur['label'] == w['label'] and abs(y0 - cur['y0']) < 0.3 * h and x0 >= cur['lastx0'] - 1:
#             cur['words'].append(w['text'])
#             cur['bbox'] = [min(cur['bbox'][0], x0), min(cur['bbox'][1], y0), max(cur['bbox'][2], x1), max(cur['bbox'][3], y1)]
#             cur['lastx0'] = x0
#         else:
#             if cur:
#                 lines.append(cur)
#             cur = dict(label=w['label'], words=[w['text']], bbox=[x0, y0, x1, y1], y0=y0, lastx0=x0)
#     if cur:
#         lines.append(cur)
#     return [dict(label=c['label'], text=' '.join(c['words']), bbox=c['bbox']) for c in lines]


# def order_lines(lines):
#     # reading order: top to bottom, left to right inside a row
#     ls = sorted(lines, key=lambda l: (l['bbox'][1] + l['bbox'][3]) / 2)
#     rows, out = [], []
#     for l in ls:
#         cy, h = (l['bbox'][1] + l['bbox'][3]) / 2, l['bbox'][3] - l['bbox'][1]
#         if rows and abs(cy - rows[-1][0]) < 0.4 * h:
#             rows[-1][1].append(l)
#         else:
#             rows.append([cy, [l]])
#     for _, r in rows:
#         out += sorted(r, key=lambda l: l['bbox'][0])
#     return out


# # ----------------------------------------------------------------------------- helpers for each model
# def letterbox(img, size, factor=1.0):
#     # resize so the long side = size*factor and paste in the top-left of a size x size canvas
#     h, w = img.shape[:2]
#     s = size * factor / max(h, w)
#     nw, nh = max(1, round(w * s)), max(1, round(h * s))
#     r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
#     border = np.concatenate([r[0], r[-1], r[:, 0], r[:, -1]], 0)
#     out = np.empty((size, size, 3), np.uint8)
#     out[:] = np.median(border, 0).astype(np.uint8)
#     out[:nh, :nw] = r
#     return out, s


# def build_det_mask(lines, s, size):
#     # detector target: 1 inside (a slightly shrunk version of) every text line, 0 elsewhere
#     m = np.zeros((size, size), np.uint8)
#     for l in lines:
#         x0, y0, x1, y1 = [v * s for v in l['bbox']]
#         h = y1 - y0
#         cy = (y0 + y1) / 2
#         hh = max(h * MASK_VSHRINK / 2, 1.0)
#         cv2.rectangle(m, (int(round(x0 + MASK_HSHRINK * h)), int(round(cy - hh))),
#                       (int(round(x1 - MASK_HSHRINK * h)), int(round(cy + hh))), 1, -1)
#     return m


# def mask_to_lines(binary, s, orig_wh, min_area=12):
#     # detector output -> one box per connected blob, back in original image coordinates
#     n, _, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=4)
#     W, H = orig_wh
#     out = []
#     for i in range(1, n):
#         x, y, w, h, area = stats[i]
#         if area < min_area or h < 2 or w < 3:
#             continue
#         cy, hh = y + h / 2, h / MASK_VSHRINK / 2
#         pad = MASK_HSHRINK * (2 * hh)
#         box = [(x - pad) / s, (cy - hh) / s, (x + w + pad) / s, (cy + hh) / s]
#         out.append(dict(bbox=[max(0, box[0]), max(0, box[1]), min(W, box[2]), min(H, box[3])]))
#     return out


# def crop_line(img, bbox, vpad=0.25, hpad=0.35):
#     H, W = img.shape[:2]
#     x0, y0, x1, y1 = bbox
#     h = y1 - y0
#     x0, x1 = int(max(0, x0 - hpad * h)), int(min(W, x1 + hpad * h))
#     y0, y1 = int(max(0, y0 - vpad * h)), int(min(H, y1 + vpad * h))
#     return img[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)]


# def crop_to_tensor(crop):
#     # line crop -> (3, 48, W) tensor, W a multiple of 4 (the recognizer shrinks the width by 4)
#     h, w = crop.shape[:2]
#     nw = int(min(MAX_W, max(16, round(w * IMG_H / max(h, 1)))))
#     nw += (-nw) % 4
#     arr = cv2.resize(crop, (nw, IMG_H), interpolation=cv2.INTER_AREA if h > IMG_H else cv2.INTER_LINEAR)
#     return torch.from_numpy(arr).permute(2, 0, 1).float().div(255).sub(0.5).div(0.5)


# def pad_crops(tensors):
#     # stack crops of different widths into one batch (padding on the right)
#     W = max(t.shape[-1] for t in tensors)
#     x = torch.zeros(len(tensors), 3, IMG_H, W)
#     for i, t in enumerate(tensors):
#         x[i, :, :, :t.shape[-1]] = t
#     return x, torch.tensor([t.shape[-1] // 4 for t in tensors])


# def geo_features(lines, W, H):
#     # size/position of each line (lines must already be in reading order) ==> (n, GEO_DIM)
#     u = math.sqrt(W * H)
#     n = len(lines)
#     hs = np.array([l['bbox'][3] - l['bbox'][1] for l in lines], float)
#     mh, med = hs.max(), np.median(hs)
#     feats = []
#     for i, l in enumerate(lines):
#         x0, y0, x1, y1 = l['bbox']
#         feats.append([(x0 + x1) / 2 / W, (y0 + y1) / 2 / H, x0 / W, x1 / W, y0 / H, (x1 - x0) / W, hs[i] / u * 10,
#                       hs[i] / mh, hs[i] / med / 2, i / max(1, n - 1), n / 30, float(W > H)])
#     return np.array(feats, np.float32)


# def assemble(lines, tags):
#     # join the lines of each tag (already in reading order) into the 5 output strings
#     return {key: ' '.join(l['text'] for l, t in zip(lines, tags) if t == tag).strip()
#             for key, tag in OUTPUT_FIELDS.items()}


# def iou(a, b):
#     ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
#     iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
#     inter = ix * iy
#     union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
#     return inter / union if union > 0 else 0.0


# def edit_distance(a, b):
#     prev = list(range(len(b) + 1))
#     for i, ca in enumerate(a, 1):
#         cur = [i]
#         for j, cb in enumerate(b, 1):
#             cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
#         prev = cur
#     return prev[-1]


# def cer(pred, gt):
#     # character error rate = edit distance / length of the ground truth
#     return edit_distance(pred, gt) / max(1, len(gt))


# def color_aug(img):
#     # cheap augmentations so a small dataset goes further
#     if random.random() < 0.8:
#         img = img[..., random.sample(range(3), 3)]      # random channel permutation = free palette diversity
#     if random.random() < 0.25:
#         img = 255 - img                                  # flip light-on-dark / dark-on-light
#     img = np.clip(img.astype(np.float32) * random.uniform(0.75, 1.25) + random.uniform(-25, 25), 0, 255).astype(np.uint8)
#     if random.random() < 0.2:
#         img = cv2.GaussianBlur(img, (0, 0), random.uniform(0.3, 0.9))
#     if random.random() < 0.25:
#         noise = np.random.normal(0, random.uniform(2, 7), img.shape)
#         img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
#     return np.ascontiguousarray(img)


# class Charset:
#     # character <-> index (0 is reserved for the CTC blank / padding)
#     def __init__(self, chars):
#         self.chars = list(chars)
#         self.idx = {c: i + 1 for i, c in enumerate(self.chars)}

#     @classmethod
#     def from_records(cls, recs):
#         s = {' '}
#         for r in recs:
#             for w in r['words']:
#                 s.update(w['text'])
#         return cls(sorted(s))

#     def __len__(self):
#         return len(self.chars)

#     def encode(self, text):                       # for the recognizer
#         return [self.idx[c] for c in text if c in self.idx]

#     def encode_unk(self, text, maxlen):           # for the tagger: unknown chars -> len+1, padded with 0
#         ids = [self.idx.get(c, len(self.chars) + 1) for c in text[:maxlen]]
#         return ids + [0] * (maxlen - len(ids))

#     def decode_ctc(self, ids):                    # collapse repeats, drop blanks
#         out, prev = [], 0
#         for i in ids:
#             if i != prev and i != 0:
#                 out.append(self.chars[i - 1])
#             prev = i
#         return ''.join(out)

#     def save(self, path):
#         json.dump(self.chars, open(path, 'w', encoding='utf-8'), ensure_ascii=False)

#     @classmethod
#     def load(cls, path):
#         return cls(json.load(open(path, encoding='utf-8')))


# # ----------------------------------------------------------------------------- datasets
# class DetDS(Dataset):
#     # whole flyer -> (image, mask of text lines)
#     def __init__(self, recs, size, train):
#         self.recs, self.size, self.train = recs, size, train

#     def __len__(self):
#         return len(self.recs)

#     def __getitem__(self, i):
#         r = self.recs[i]
#         img, lines = read_rgb(r['path']), group_lines(r['words'])
#         x, s = letterbox(img, self.size, random.uniform(0.7, 1.0) if self.train else 1.0)
#         mask = build_det_mask(lines, s, self.size)
#         if self.train:
#             x = color_aug(x)
#         x = torch.from_numpy(x).permute(2, 0, 1).float().div(255).sub(0.5).div(0.5)
#         return x, torch.from_numpy(mask).float()[None]


# class LineDS(Dataset):
#     # one text line -> (crop tensor, character ids, text)
#     def __init__(self, recs, charset, train):
#         self.cs, self.train = charset, train
#         self.items = [(r['path'], l['bbox'], l['text']) for r in recs for l in group_lines(r['words'])]

#     def __len__(self):
#         return len(self.items)

#     def __getitem__(self, i):
#         path, bb, text = self.items[i]
#         img = read_cached(path)
#         if self.train:    # imitate an imperfect detector: random padding and small shifts
#             h = bb[3] - bb[1]
#             jit = lambda: random.uniform(-0.04, 0.04) * h
#             bb = [bb[0] + jit(), bb[1] + jit(), bb[2] + jit(), bb[3] + jit()]
#             crop = color_aug(crop_line(img, bb, random.uniform(0.1, 0.45), random.uniform(0.1, 0.6)))
#         else:
#             crop = crop_line(img, bb)
#         return crop_to_tensor(crop), self.cs.encode(text), text


# def collate_lines(batch):
#     x, lens = pad_crops([t for t, _, _ in batch])
#     targets = [torch.tensor(e, dtype=torch.long) for _, e, _ in batch]
#     return x, lens, torch.cat(targets), torch.tensor([len(t) for t in targets]), [t for _, _, t in batch]


# class TaggerDS(Dataset):
#     # one flyer -> (chars of every line, geometry of every line, tag of every line)
#     def __init__(self, recs, charset, train):
#         self.recs, self.cs, self.train = recs, charset, train

#     def __len__(self):
#         return len(self.recs)

#     def get_sample(self, i):
#         r = self.recs[i]
#         lines = order_lines(group_lines(r['words']))
#         geo = geo_features(lines, r['width'], r['height'])
#         texts = [l['text'] for l in lines]
#         if self.train:    # imitate OCR mistakes + a little detector jitter
#             def noisy(t):
#                 o = []
#                 for c in t:
#                     p = random.random()
#                     if p < 0.015:
#                         continue
#                     o.append(random.choice(self.cs.chars) if p < 0.03 else c)
#                 return ''.join(o) or t
#             texts = [noisy(t) for t in texts]
#             geo = geo + np.random.normal(0, 0.004, geo.shape).astype(np.float32)
#         chars = torch.tensor([self.cs.encode_unk(t, MAX_CHARS) for t in texts])
#         tags = torch.tensor([TAG_ID[l['label']] for l in lines])
#         return chars, torch.from_numpy(geo), tags, lines

#     def __getitem__(self, i):
#         return self.get_sample(i)[:3]


# def collate_flyers(batch):
#     L, n = max(c.shape[0] for c, _, _ in batch), len(batch)
#     chars = torch.zeros(n, L, MAX_CHARS, dtype=torch.long)
#     geo = torch.zeros(n, L, GEO_DIM)
#     y = torch.full((n, L), -100, dtype=torch.long)       # -100 = padding, ignored by the loss
#     for i, (c, g, t) in enumerate(batch):
#         chars[i, :len(c)], geo[i, :len(c)], y[i, :len(c)] = c, g, t
#     return chars, geo, y


# # ----------------------------------------------------------------------------- the one class main() uses
# class FlyerDataLoader:
#     def __init__(self, data_path, batch_size_det=8, batch_size_ocr=32, batch_size_tagger=16, det_size=768):
#         # train on the train+val flyers, test on the test flyers (no model selection on the test set)
#         self.train_recs = load_records(data_path, 'train') + load_records(data_path, 'val')
#         self.test_recs = load_records(data_path, 'test')
#         self.charset = Charset.from_records(self.train_recs + self.test_recs)
#         self.det_size = det_size

#         # 1) text-line detector: whole flyer -> line mask
#         self.det_train_loader = DataLoader(DetDS(self.train_recs, det_size, True), batch_size_det, shuffle=True,
#                                            num_workers=NUM_WORKERS, drop_last=True)
#         self.det_test_loader = DataLoader(DetDS(self.test_recs, det_size, False), batch_size_det, shuffle=False,
#                                           num_workers=NUM_WORKERS)
#         # 2) recognizer: one text line crop -> its characters
#         self.ocr_train_loader = DataLoader(LineDS(self.train_recs, self.charset, True), batch_size_ocr, shuffle=True,
#                                            num_workers=NUM_WORKERS, collate_fn=collate_lines, drop_last=True)
#         self.ocr_test_loader = DataLoader(LineDS(self.test_recs, self.charset, False), batch_size_ocr, shuffle=False,
#                                           num_workers=NUM_WORKERS, collate_fn=collate_lines)
#         # 3) tagger: all lines of a flyer -> a tag for each line
#         self.tagger_train_loader = DataLoader(TaggerDS(self.train_recs, self.charset, True), batch_size_tagger, shuffle=True,
#                                               collate_fn=collate_flyers)
#         self.tagger_test_dataset = TaggerDS(self.test_recs, self.charset, False)   # tested one flyer at a time


# def main_test_DataLoader():
#     # quick look at what each loader gives (like main_test_DataLoader in the MNIST project)
#     import sys
#     data_path = sys.argv[1] if len(sys.argv) > 1 else './flyer_dataset'
#     loaders = FlyerDataLoader(data_path)
#     print('train flyers:', len(loaders.train_recs), ' test flyers:', len(loaders.test_recs), ' charset size:', len(loaders.charset))
#     x, y = next(iter(loaders.det_train_loader))
#     print('detector batch: images', tuple(x.shape), ' masks', tuple(y.shape))
#     x, lens, tg, tl, texts = next(iter(loaders.ocr_train_loader))
#     print('recognizer batch: crops', tuple(x.shape), ' example line:', repr(texts[0]))
#     c, g, y = next(iter(loaders.tagger_train_loader))
#     print('tagger batch: chars', tuple(c.shape), ' geometry', tuple(g.shape), ' tags', tuple(y.shape))


# if __name__ == '__main__':
#     main_test_DataLoader()
