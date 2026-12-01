#!/usr/bin/env python3
"""Generate a labelled synthetic event-flyer dataset.

usage: python generate.py --n 500 --out dataset --seed 0
Outputs: images/*.jpg, annotations.jsonl, fields.csv, preview.jpg, stats.json
"""
import argparse, csv, json, os, random, sys, time
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render
from PIL import Image, ImageDraw

FIELDS = ["title", "description", "location", "day", "time"]
COL = {"title": "#e6194b", "description": "#4363d8", "location": "#3cb44b", "day": "#f58231", "time": "#911eb4", "contact": "#808080", "other": "#000000"}


def union(bs):
    return [min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)]


def clip(b, W, H):
    return [int(round(max(0, min(W, b[0])))), int(round(max(0, min(H, b[1])))), int(round(min(W, max(0, b[2])))), int(round(min(H, max(0, b[3]))))]


def build(seed, idx, out):
    res = render.render_flyer(seed)
    ctx, img = res["ctx"], res["img"]
    W, H = img.size
    fields = {}
    for f in FIELDS:
        ls = [l for l in ctx.lines if l["label"] == f]
        if not ls:
            return None
        bb = [clip(l["bbox"], W, H) for l in ls]
        if any(b[2] - b[0] < 4 or b[3] - b[1] < 4 for b in bb):
            return None
        fields[f] = {"text": " ".join(l["text"] for l in ls), "bbox": union(bb),
                     "lines": [{"text": l["text"], "bbox": b, "quad": [[round(p[0], 1), round(p[1], 1)] for p in l["quad"]]} for l, b in zip(ls, bb)]}
    ev = ctx.ev
    fields["day"]["normalized"] = ev["day_meta"]
    fields["time"]["normalized"] = ev["time_meta"]
    fields["location"]["normalized"] = ev["location_meta"]
    words = [{"text": w["text"], "bbox": clip(w["bbox"], W, H), "quad": [[round(p[0], 1), round(p[1], 1)] for p in w["quad"]], "label": w["label"]} for w in ctx.words]
    name = f"flyer_{idx:05d}.jpg"
    img.save(os.path.join(out, "images", name), quality=random.Random(seed).choice([80, 85, 90, 95]))
    th = ctx.th
    rec = {"image": f"images/{name}", "width": W, "height": H, "seed": seed, "event_category": ev["category"], "fields": fields,
           "contact_text": ev["contact"], "words": words,
           "style": {"layout": res["layout"], "capture": res["mode"], "backdrop": res["backdrop"], "degradations": res["ops"],
                     "background": th["bg_kind"], "mood": th["mood"], "title_font": th["title_family"], "body_font": th["body_family"],
                     "title_uppercase": th["upper"]}}
    return rec


def preview(recs, out, n=24):
    tiles = []
    for rec in recs[:n]:
        im = Image.open(os.path.join(out, rec["image"])).convert("RGB")
        d = ImageDraw.Draw(im)
        for w in rec["words"]:
            d.rectangle(w["bbox"], outline=COL[w["label"]], width=max(2, im.width // 300))
        im.thumbnail((360, 360))
        tiles.append(im)
    cols = 6
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 370, rows * 370), "white")
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * 370 + 5, (i // cols) * 370 + 5))
    sheet.save(os.path.join(out, "preview_with_boxes.jpg"), quality=85)


def jacc(a, b):
    return len(a & b) / max(1, len(a | b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--out", default="dataset")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--capture", choices=["digital", "photo"], default="digital")
    a = ap.parse_args()
    render.CAPTURE = a.capture
    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    recs, seed, t0 = [], a.seed * 1_000_003, time.time()
    seen_titles, seen_locs, seen_descs = set(), set(), []
    while len(recs) < a.n:
        seed += 1
        try:
            rec = build(seed, len(recs) + 1, a.out)
        except Exception as e:  # skip any degenerate sample
            print("skip", seed, repr(e)[:80])
            continue
        if rec is None or rec["fields"]["title"]["text"].lower() in seen_titles:
            continue
        dt_ = set(rec["fields"]["description"]["text"].lower().split())
        lt_ = rec["fields"]["location"]["text"].lower()
        if lt_ in seen_locs or any(jacc(dt_, o) > 0.6 for o in seen_descs):
            os.remove(os.path.join(a.out, rec["image"]))
            continue
        seen_titles.add(rec["fields"]["title"]["text"].lower())
        seen_locs.add(lt_)
        seen_descs.append(dt_)
        recs.append(rec)
        if len(recs) % 50 == 0:
            print(len(recs), f"{time.time() - t0:.0f}s", flush=True)
    rr = random.Random(a.seed)
    for rec in recs:
        x = rr.random()
        rec["split"] = "train" if x < 0.8 else ("val" if x < 0.9 else "test")
    with open(os.path.join(a.out, "annotations.jsonl"), "w") as f:
        for rec in recs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(os.path.join(a.out, "fields.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "split", "event_category", "title", "description", "location", "day", "time"])
        for rec in recs:
            w.writerow([rec["image"], rec["split"], rec["event_category"]] + [rec["fields"][k]["text"] for k in FIELDS])
    preview(recs, a.out)
    # diversity stats
    descs = [rec["fields"]["description"]["text"] for rec in recs]
    locs = [rec["fields"]["location"]["text"] for rec in recs]
    toks = [set(d.lower().split()) for d in descs]
    import random as R
    pairs = [(R.Random(1).randrange(len(toks)), R.Random(2).randrange(len(toks)))]
    rs = R.Random(3)
    sims = [jacc(toks[i], toks[j]) for i, j in (rs.sample(range(len(toks)), 2) for _ in range(3000))]
    stats = {"images": len(recs), "event_categories": len(set(r_["event_category"] for r_ in recs)),
             "unique_titles": len(set(r_["fields"]["title"]["text"] for r_ in recs)), "unique_descriptions": len(set(descs)),
             "unique_locations": len(set(locs)), "mean_pairwise_desc_jaccard": round(sum(sims) / len(sims), 3),
             "max_pairwise_desc_jaccard_sampled": round(max(sims), 3),
             "category_counts": Counter(r_["event_category"] for r_ in recs).most_common(),
             "layout_counts": Counter(r_["style"]["layout"] for r_ in recs), "capture_counts": Counter(r_["style"]["capture"] for r_ in recs),
             "split_counts": Counter(r_["split"] for r_ in recs)}
    json.dump(stats, open(os.path.join(a.out, "stats.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in stats.items() if k != "category_counts"}, indent=1))


if __name__ == "__main__":
    main()
