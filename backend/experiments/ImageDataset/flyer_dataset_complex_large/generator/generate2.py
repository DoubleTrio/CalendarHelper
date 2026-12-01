#!/usr/bin/env python3
"""Generate a labelled dataset of COMPLEX event flyers (curved/rotated text, photos, illustrations, mixed fonts).

usage: python generate2.py --n 500 --out flyer_dataset_complex --seed 3 [--extra-fonts C:\\Windows\\Fonts]
Outputs: images/*.jpg, annotations.jsonl, fields.csv, preview_with_boxes.jpg, stats.json
"""
import argparse, csv, glob, json, math, os, random, sys, time
from collections import Counter
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backend.experiments.ImageDataset.flyer_dataset_complex_large.generator.content as C
import backend.experiments.ImageDataset.flyer_dataset_complex_large.generator.engine as E
import backend.experiments.ImageDataset.flyer_dataset_complex_large.generator.templates2 as T
from PIL import Image, ImageDraw

FIELDS = ["title", "description", "location", "day", "time"]
COLORS = {"title": "#e6194b", "description": "#4363d8", "location": "#3cb44b", "day": "#f58231", "time": "#911eb4", "contact": "#808080", "other": "#000000"}
SIZES = {"speakers": [(1080, 1350), (1000, 1250), (1080, 1440)], "arch": [(1600, 900), (1000, 1300), (1080, 1080), (1920, 1080)],
         "invite": [(1000, 1400), (1100, 1500)], "poster": [(1000, 1300), (1080, 1400)], "retro": [(1000, 1300), (1080, 1400)],
         "stamp": [(1000, 1300), (1080, 1350), (1100, 1100)], "collage": [(1000, 1300), (1080, 1080), (1080, 1350)],
         "split": [(1000, 1300), (1600, 900), (1080, 1350), (1080, 1080)], "ribbon": [(1000, 1300), (1080, 1350), (1000, 1250)],
         "typeposter": [(1000, 1300), (1080, 1350), (1100, 1100), (1000, 1500)]}
WEIGHTS = {"speakers": 1.0, "arch": 1.3, "invite": 1.1, "poster": 1.2, "retro": 1.1, "stamp": 1.0, "collage": 1.0}
BAD_FONT = ("wingding", "webding", "symbol", "dingbat", "marlett", "emoji", "bookshelf", "holomdl", "segmdl", "sansserifcollection", "mtextra", "ocr", "barcode")


def load_extra_fonts(d):
    from PIL import ImageFont
    out = []
    for p in glob.glob(os.path.join(d, "*.ttf")) + glob.glob(os.path.join(d, "*.otf")):
        if any(b in os.path.basename(p).lower() for b in BAD_FONT):
            continue
        try:
            f = ImageFont.truetype(p, 60)
            if f.getbbox("Hag")[2] > 20 and f.getlength("Hello World 0123") > 150:
                out.append(p)
        except Exception:
            pass
    return out


def vary_title(r, title, maxw, maxc):
    """many event types have a handful of fixed titles: qualify some of them so 1000 flyers do not repeat"""
    if r.random() > 0.6:
        return title
    cands = [f"{r.choice(C.PLACE)} {title}", f"The {r.choice(C.PLACE)} {title}", f"{r.choice(C.SEASON)} {title}", f"{title} {r.randint(2, 30)}",
             f"{C.ordinal(r.randint(2, 30))} Annual {title}", f"{title}: {r.choice(C.SEASON)} Edition", f"{title} at {r.choice(C.PLACE)}",
             f"{r.choice(C.FIRST)}'s {title}", f"{r.choice(C.LAST)} {title}", f"{title} {r.choice(['Live', 'Night', 'Weekend', 'Bash', 'Fest', 'Meetup', 'Social'])}"]
    r.shuffle(cands)
    for c in cands:
        if len(c.split()) <= maxw and len(c) <= maxc:
            return c
    return title


def pick_event(r, tname):
    maxw, maxc = (4, 30) if tname in ("arch", "stamp") else (6, 44)
    for _ in range(80):
        ev = C.make_event(r)
        t = ev["title"]
        if len(t.split()) <= maxw and len(t) <= maxc and "'" not in t[:1]:
            ev["title"] = vary_title(r, t, maxw, maxc)
            return ev
    return ev


def inter_area(q1, q2):
    a, b = np.array(q1, np.float32), np.array(q2, np.float32)
    try:
        return cv2.intersectConvexConvex(a, b)[0]
    except Exception:
        return 0.0


def validate(S, has_desc):
    labels = {l["label"] for l in S.lines}
    if not all(f in labels for f in ["title", "location", "day", "time"]) or (has_desc and "description" not in labels):
        return "missing field"
    W, H = S.W, S.H
    for w in S.words:
        x0, y0, x1, y1 = w["bbox"]
        area = max(1e-6, (x1 - x0) * (y1 - y0))
        iw = max(0, min(x1, W) - max(x0, 0))
        ih = max(0, min(y1, H) - max(y0, 0))
        if iw * ih < 0.97 * area:
            return "text off canvas [%s %s]" % (S.tname, w["label"])
        if not any(ch.isalnum() for ch in w["text"]):
            continue                    # bullets / dashes are legitimately tiny
        qd = np.array(w["quad"])
        side = min(np.linalg.norm(qd[1] - qd[0]), np.linalg.norm(qd[2] - qd[1]))
        if side < 9:
            return "text too small [%s %s]" % (S.tname, w["label"])
    ls = S.lines
    for i in range(len(ls)):
        for j in range(i + 1, len(ls)):
            a, b = ls[i], ls[j]
            if a["group"] == b["group"]:
                continue
            ax, bx = a["bbox"], b["bbox"]
            if ax[2] < bx[0] or bx[2] < ax[0] or ax[3] < bx[1] or bx[3] < ax[1]:
                continue
            sa, sb = a.get("chars") or [a["quad"]], b.get("chars") or [b["quad"]]     # per-glyph boxes for curved text (hulls fill the concave side)
            ar = min(sum(cv2.contourArea(np.array(p, np.float32)) for p in sa), sum(cv2.contourArea(np.array(p, np.float32)) for p in sb))
            if ar > 0 and sum(inter_area(p, q) for p in sa for q in sb) > 0.12 * ar:
                return "text overlap [%s %s/%s]" % (S.tname, a["label"], b["label"])
    return None


ORDER = ["speakers", "arch", "invite", "poster", "retro", "stamp", "collage", "split", "ribbon", "typeposter", "arch", "stamp"]   # cycle => balanced templates, ~33% curved


SEEN = dict(t=set(), l=set(), d=[])      # titles / locations / descriptions already used (this run + excluded earlier datasets)


def jacc(a, b):
    return len(a & b) / max(1, len(a | b))


def build(seed, idx, out, tname=None):
    r = random.Random(seed)
    tname = tname or r.choices(list(T.TEMPLATES), [WEIGHTS[t] for t in T.TEMPLATES])[0]
    ev = T.prep(r, pick_event(r, tname), T.P_DESC[tname])
    d0 = set(ev["desc_candidate"].lower().split())   # duplicate check BEFORE the (slow) rendering; same test with or without a shown description
    if ev["title"].lower() in SEEN["t"] or ev["location"].lower().replace("\n", " ") in SEEN["l"] or any(jacc(d0, o) > 0.6 for o in SEEN["d"]):
        return None, "duplicate"
    W, H = r.choice(SIZES[tname])
    S = E.Scene(W, H, r)
    S.tname = tname
    th = T.make_theme(r, ev, light=tname in T.LIGHT_THEME)
    T.TEMPLATES[tname](S, ev, th)
    why = validate(S, bool(ev["desc"]))
    if why:
        return None, why
    img = S.img
    scale = 1.0
    ops = []
    if r.random() < 0.3:
        scale = r.uniform(0.55, 0.85)
        img = img.resize((int(W * scale), int(H * scale)), Image.LANCZOS)
        ops.append(f"downscale{scale:.2f}")

    def sq(q):
        return [[round(p[0] * scale, 1), round(p[1] * scale, 1)] for p in q]

    def bb(q):
        xs, ys = [p[0] for p in q], [p[1] for p in q]
        return [int(round(min(xs))), int(round(min(ys))), int(round(max(xs))), int(round(max(ys)))]
    w2, h2 = img.size
    def entry(d, keep):
        o = dict(text=d["text"], label=d["label"], quad=sq(d["quad"]), bbox=bb(sq(d["poly"])), curved=d["curved"], **keep)
        if d["curved"]:
            o["polygon"] = sq(d["poly"])        # convex hull of a curved word (the quad is its min-area rectangle)
            if d.get("chars"):
                o["char_quads"] = [sq(c) for c in d["chars"]]     # one tight quad per glyph
        return o
    words = [entry(w, dict(line_group=w["group"])) for w in S.words]
    lines = [entry(l, dict(id=l["id"], group=l["group"])) for l in S.lines]
    fields = {}
    for f in FIELDS:
        ls = [l for l in lines if l["label"] == f]
        fields[f] = dict(text=" ".join(l["text"] for l in ls), bbox=([min(l["bbox"][0] for l in ls), min(l["bbox"][1] for l in ls), max(l["bbox"][2] for l in ls), max(l["bbox"][3] for l in ls)] if ls else None),
                         lines=[dict(text=l["text"], bbox=l["bbox"], quad=l["quad"], curved=l["curved"]) for l in ls])
    fields["day"]["normalized"] = ev["day_meta"]
    fields["time"]["normalized"] = ev["time_meta"]
    fields["location"]["normalized"] = ev["location_meta"]
    name = f"flyer_{idx:05d}.jpg"
    img.save(os.path.join(out, "images", name), quality=r.choice([82, 88, 92, 95]))
    rot = any(abs(np.degrees(np.arctan2(l["quad"][1][1] - l["quad"][0][1], l["quad"][1][0] - l["quad"][0][0]))) > 1.5 for l in lines if not l["curved"])
    rec = dict(image=f"images/{name}", width=w2, height=h2, seed=seed, event_category=ev["category"], has_description=bool(ev["desc"]), fields=fields,
               contact_text=" ".join(l["text"] for l in lines if l["label"] == "contact"), words=words, lines=lines,
               style=dict(template=tname, mood=th["mood"], title_font=os.path.basename(th["title"]), has_curved_text=any(l["curved"] for l in lines),
                          has_rotated_text=rot, degradations=ops))
    return rec, None


def preview(recs, out, n=24):
    tiles = []
    for rec in recs[:n]:
        im = Image.open(os.path.join(out, rec["image"])).convert("RGB")
        d = ImageDraw.Draw(im)
        for w in rec["words"]:
            d.polygon([tuple(p) for p in w["quad"]], outline=COLORS[w["label"]], width=max(2, im.width // 350))
        im.thumbnail((360, 360))
        tiles.append(im)
    cols = 6
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 370, rows * 370), "white")
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * 370 + 5, (i // cols) * 370 + 5))
    sheet.save(os.path.join(out, "preview_with_boxes.jpg"), quality=85)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--out", default="flyer_dataset_complex")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude", nargs="*", default=[], help="earlier dataset folders: titles/locations/descriptions already used there are not reused")
    ap.add_argument("--resume", action="store_true", help="continue an interrupted run in --out (uses annotations.partial.jsonl)")
    ap.add_argument("--extra-fonts", default=None, help="folder of .ttf/.otf files to mix into the title fonts (e.g. C:\\Windows\\Fonts)")
    a = ap.parse_args()
    if a.extra_fonts:
        E.EXTRA_FONTS.extend(load_extra_fonts(a.extra_fonts))
        print("extra fonts usable:", len(E.EXTRA_FONTS))
    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    recs, seed, t0, rej = [], a.seed * 1_000_003, time.time(), Counter()
    seen_t, seen_l, seen_d = SEEN["t"], SEEN["l"], SEEN["d"]
    for d_ in a.exclude:
        for ln in open(os.path.join(d_, "annotations.jsonl"), encoding="utf-8"):
            f_ = json.loads(ln)["fields"]
            seen_t.add(f_["title"]["text"].lower())
            seen_l.add(f_["location"]["text"].lower())
            if f_["description"]["text"]:
                seen_d.append(set(f_["description"]["text"].lower().split()))
    n_excl = len(seen_t)
    partial = os.path.join(a.out, "annotations.partial.jsonl")
    if a.resume and os.path.exists(partial):
        for ln in open(partial, encoding="utf-8"):
            rec_ = json.loads(ln)
            recs.append(rec_)
            seen_t.add(rec_["fields"]["title"]["text"].lower()); seen_l.add(rec_["fields"]["location"]["text"].lower())
            if rec_["fields"]["description"]["text"]:
                seen_d.append(set(rec_["fields"]["description"]["text"].lower().split()))
        seed = max(r_["seed"] for r_ in recs) if recs else seed
        print("resumed with", len(recs), "flyers", flush=True)
    elif os.path.exists(partial):
        os.remove(partial)
    while len(recs) < a.n:
        seed += 1
        try:
            rec, why = build(seed, len(recs) + 1, a.out, ORDER[len(recs) % len(ORDER)])
        except Exception as e:
            rej["exception: " + repr(e)[:60]] += 1
            continue
        if rec is None:
            rej[why] += 1
            continue
        t_ = rec["fields"]["title"]["text"].lower()
        l_ = rec["fields"]["location"]["text"].lower()
        d_ = set(rec["fields"]["description"]["text"].lower().split())
        if t_ in seen_t or l_ in seen_l or (d_ and any(jacc(d_, o) > 0.6 for o in seen_d)):
            os.remove(os.path.join(a.out, rec["image"]))
            rej["duplicate"] += 1
            continue
        seen_t.add(t_); seen_l.add(l_)
        if d_:
            seen_d.append(d_)
        recs.append(rec)
        with open(partial, "a", encoding="utf-8") as pf:
            pf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if len(recs) % 25 == 0:
            print(len(recs), f"{time.time() - t0:.0f}s", dict(rej.most_common(4)), flush=True)
    rr = random.Random(a.seed)
    for rec in recs:
        x = rr.random()
        rec["split"] = "train" if x < 0.8 else ("val" if x < 0.9 else "test")
    with open(os.path.join(a.out, "annotations.jsonl"), "w", encoding="utf-8") as f:
        for rec in recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(os.path.join(a.out, "fields.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "split", "event_category", "template", "title", "description", "location", "day", "time"])
        for rec in recs:
            w.writerow([rec["image"], rec["split"], rec["event_category"], rec["style"]["template"]] + [rec["fields"][k]["text"] for k in FIELDS])
    preview(recs, a.out)
    if os.path.exists(partial):
        os.remove(partial)
    stats = dict(images=len(recs), event_categories=len({r_["event_category"] for r_ in recs}), unique_titles=len({r_['fields']['title']['text'] for r_ in recs}), unique_locations=len({r_['fields']['location']['text'] for r_ in recs}), excluded_earlier_titles=n_excl,
                 with_description=sum(r_["has_description"] for r_ in recs), without_description=sum(not r_["has_description"] for r_ in recs),
                 with_curved_text=sum(r_["style"]["has_curved_text"] for r_ in recs), with_rotated_text=sum(r_["style"]["has_rotated_text"] for r_ in recs),
                 templates=Counter(r_["style"]["template"] for r_ in recs), rejected_while_generating=dict(rej), split=Counter(r_["split"] for r_ in recs))
    json.dump(stats, open(os.path.join(a.out, "stats.json"), "w"), indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
