#!/usr/bin/env python3
"""Test the flyer model on hand-labelled images.  
    Reports:
   1) average overall accuracy per example,  2) average accuracy per field,  3) average processing time per example.

TO RUN:
step 1: make an empty labels file with one row per image in the folder
   python test_model.py --images my_test_flyers --make-template labels.csv
   
step 2: fill labels.csv in (Excel is fine, save as CSV UTF-8), then test
   python test_model.py --images my_test_flyers --labels labels.csv --ref-date 2026-11-10

HOW TO LABEL (one row per image; leave a cell blank when the flyer does not say it):
   image        file name of the flyer, e.g. flyer1.png
   title        exactly as printed on the flyer
   date         YYYY-MM-DD of the (first) day, e.g. 2026-10-29. Blank if there is only "Every Friday" / no date
   start_time   24-hour HH:MM, e.g. 7 PM -> 19:00. The start or show time, NOT the doors time. Blank if no time
   end_time     24-hour HH:MM, ONLY if the flyer prints an end time (otherwise blank: the app guesses 1 hour)
   location     venue/address exactly as printed, all lines joined with spaces
   description  exactly as printed, one line. BLANK MEANS "this flyer has no description"
   recurring    yes if the flyer says the event repeats (every Friday, weekly, monthly...), otherwise no

--ref-date is what "today" is for flyers that print no year. Use a date shortly before the events on your flyers
(the model picks the next matching date on/after it), and label the 'date' column with the year that gives.

SCORING
   text fields (title, location, description): "exact" = same after ignoring capital letters and extra spaces;
       "similarity" = share of characters that match (so one typo costs a little, not everything)
   date, start_time, end_time, recurring: right or wrong
   overall accuracy of one example = the average of its field scores (text fields use similarity)
   "perfect example" = every labelled field exactly right
   processing time = from the image file to the final calendar fields, model already loaded (one untimed warm-up first)
"""
import argparse
import csv
import json
import re
import statistics
import sys
import time
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp"}
TEXT_FIELDS = ("title", "location", "description")
FIELDS = ("title", "date", "start_time", "end_time", "location", "description", "recurring")      # order of the reports
COLUMNS = ("image",) + FIELDS


# ----------------------------------------------------------------------------------------------- scoring helpers
def norm(s):
    s = (s or "").casefold()
    for a, b in (("–", "-"), ("—", "-"), ("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"')):
        s = s.replace(a, b)
    return re.sub(r"\s+", " ", s).strip()


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def similarity(a, b):
    """1.0 = same text, 0.0 = nothing in common"""
    a, b = norm(a), norm(b)
    if not a and not b:
        return 1.0
    return max(0.0, 1.0 - edit_distance(a, b) / max(len(a), len(b)))


def score_example(gt, pred):
    """-> {field: (exact: bool, score 0..1)} for the fields that are labelled on this flyer.
    pred = None (the model crashed) scores every labelled field 0."""
    scores = {}
    for f in FIELDS:
        label = gt[f]
        scored = (label not in (None, "")) or f in ("description", "recurring")       # blank description = "has none", blank recurring = no
        if not scored:
            continue
        if pred is None:
            scores[f] = (False, 0.0)
        elif f in TEXT_FIELDS:
            scores[f] = (norm(label) == norm(pred[f]), similarity(label, pred[f]))
        elif f == "recurring":
            ok = bool(label) == bool(pred[f])
            scores[f] = (ok, float(ok))
        else:
            ok = label == pred[f]
            scores[f] = (ok, float(ok))
    return scores


# ----------------------------------------------------------------------------------------------- labels file
def make_template(images_dir, out_csv):
    names = sorted(p.name for p in Path(images_dir).iterdir() if p.suffix.lower() in IMAGE_TYPES)
    if not names:
        sys.exit(f"No images (png/jpg/webp) found in {images_dir}")
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:           # utf-8-sig: Excel opens it correctly
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for n in names:
            w.writerow([n] + [""] * len(FIELDS))
    print(f"Wrote {out_csv} with {len(names)} rows. Fill it in (see the top of this file for how), then run the test.")


def read_labels(csv_path, images_dir):
    items, problems = [], []
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for n, row in enumerate(rows, 2):                                          # row 1 is the header
        row = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
        if "start_date" in row and "date" not in row:
            row["date"] = row["start_date"]
        name = row.get("image", "")
        if not name:
            continue
        path = Path(images_dir) / name
        if not path.exists():
            problems.append(f"row {n}: image {name!r} not found in {images_dir}")
        if row.get("date") and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", row["date"]):
            problems.append(f"row {n}: date {row['date']!r} must look like 2026-10-29")
        for t in ("start_time", "end_time"):
            if row.get(t) and not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", row[t]):
                problems.append(f"row {n}: {t} {row[t]!r} must be 24-hour HH:MM, like 19:00")
        rec = row.get("recurring", "").lower()
        if rec not in ("", "yes", "no", "y", "n", "true", "false", "1", "0"):
            problems.append(f"row {n}: recurring {row['recurring']!r} must be yes or no")
        items.append(dict(image=str(path), name=name, recurring=rec in ("yes", "y", "true", "1"),
                          **{f: (row.get(f) or None) if f not in TEXT_FIELDS else row.get(f, "") for f in FIELDS if f != "recurring"}))
    if problems:
        sys.exit("Please fix the labels file:\n  " + "\n  ".join(problems))
    if not items:
        sys.exit("The labels file has no rows.")
    return items


# ----------------------------------------------------------------------------------------------- the model
def load_model(results_dir, ref):
    """-> predict(path) = the fields the app would use for that flyer"""
    from Flyer_Calendar import normalize_calendar
    from Flyer_Classification import FlyerExtractor
    extractor = FlyerExtractor(str(results_dir))

    def predict(path):
        r = extractor(str(path))                                              # detector -> recognizer -> tagger -> text fields
        cal = normalize_calendar(r["date"], r["time"], r["recurrence"], ref=ref)
        return dict(title=r["title"], location=r["location"], description=r["description"], date=cal["start_date"],
                    start_time=cal["start_time"], end_time=None if cal["end_time_guessed"] else cal["end_time"],
                    recurring=bool(r["recurrence"]["is_recurring"]), raw_date=r["date"], raw_time=r["time"])
    return predict


# ----------------------------------------------------------------------------------------------- running + reporting
def run_test(items, predict, log=print):
    """runs every flyer through predict() and returns one result dict per flyer"""
    try:                                                                       # untimed warm-up: the first call is always slower
        predict(items[0]["image"])
    except Exception:
        pass
    results = []
    for i, gt in enumerate(items, 1):
        t0 = time.perf_counter()
        try:
            pred, err = predict(gt["image"]), None
        except Exception as e:
            pred, err = None, repr(e)[:150]
        seconds = time.perf_counter() - t0
        scores = score_example(gt, pred)
        overall = sum(s for _, s in scores.values()) / len(scores) if scores else float("nan")
        perfect = bool(scores) and all(ok for ok, _ in scores.values())
        results.append(dict(name=gt["name"], seconds=None if err else seconds, error=err, pred=pred, scores=scores, overall=overall, perfect=perfect))
        status = f"ERROR {err}" if err else f"overall {100 * overall:5.1f}%" + ("  perfect" if perfect else "")
        log(f"[{i:>3}/{len(items)}] {gt['name']:<34} {'' if err else f'{seconds:5.2f} s  '}{status}")
        for f, (ok, s) in scores.items():
            if not ok and pred is not None:
                shown = f"similarity {100 * s:.0f}%" if f in TEXT_FIELDS and s > 0 else "WRONG"
                log(f"        {f:<11} {shown:<16} expected {str(gt[f])[:60]!r}  got {str(pred[f])[:60]!r}")
    return results


def summarize(results):
    fields = {}
    for f in FIELDS:
        sc = [r["scores"][f] for r in results if f in r["scores"]]
        if sc:
            fields[f] = dict(n=len(sc), exact=100 * sum(ok for ok, _ in sc) / len(sc), score=100 * sum(s for _, s in sc) / len(sc))
    times = [r["seconds"] for r in results if r["seconds"] is not None]
    overall = [r["overall"] for r in results if r["overall"] == r["overall"]]
    return dict(
        examples=len(results), crashed=sum(r["error"] is not None for r in results),
        overall_accuracy_per_example=100 * statistics.mean(overall) if overall else float("nan"),
        perfect_examples=100 * sum(r["perfect"] for r in results) / len(results),
        fields=fields,
        seconds=dict(mean=statistics.mean(times) if times else float("nan"), median=statistics.median(times) if times else float("nan"),
                     fastest=min(times) if times else float("nan"), slowest=max(times) if times else float("nan"), total=sum(times)))


def print_summary(s):
    print("\n" + "=" * 70)
    print(f"RESULTS on {s['examples']} labelled flyers" + (f"  ({s['crashed']} crashed and count as wrong)" if s["crashed"] else ""))
    print("=" * 70)
    print(f"Average overall accuracy per example : {s['overall_accuracy_per_example']:6.2f} %   (average of each flyer's field scores)")
    print(f"Examples with EVERY field exactly right: {s['perfect_examples']:5.2f} %")
    print("\nAverage accuracy per field (only flyers where that field is labelled):")
    print(f"  {'field':<12}{'flyers':>8}{'exact %':>10}{'score %':>10}   (score = text similarity for title/location/description)")
    print("  " + "-" * 56)
    for f, v in s["fields"].items():
        print(f"  {f:<12}{v['n']:>8}{v['exact']:>10.1f}{v['score']:>10.1f}")
    t = s["seconds"]
    print(f"\nAverage processing time per example   : {t['mean']:.2f} s   (median {t['median']:.2f}, fastest {t['fastest']:.2f}, slowest {t['slowest']:.2f}, total {t['total']:.1f})")


def save_results(out_dir, summary, results):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(out / "per_example.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["image", "seconds", "overall_accuracy", "perfect"] + [f"{x}_score" for x in FIELDS] + ["pred_" + x for x in FIELDS] + ["raw_date_read", "raw_time_read", "error"])
        for r in results:
            p = r["pred"] or {}
            w.writerow([r["name"], r["seconds"], round(r["overall"], 4), r["perfect"]] + [round(r["scores"][x][1], 3) if x in r["scores"] else "" for x in FIELDS]
                       + [p.get(x, "") for x in FIELDS] + [p.get("raw_date", ""), p.get("raw_time", ""), r["error"] or ""])
    print(f"\nSaved summary.json and per_example.csv in {out}/")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="folder with the test flyers")
    ap.add_argument("--labels", help="the hand-labelled CSV")
    ap.add_argument("--make-template", metavar="CSV", help="write an empty labels file for the images and stop")
    ap.add_argument("--ref-date", default=date.today().isoformat(), help="what 'today' is for flyers with no year (YYYY-MM-DD)")
    ap.add_argument("--results", type=Path, default=HERE / "results", help="folder with det.pt, ocr.pt, tagger.pt, charset.json")
    ap.add_argument("--out", default="test_results")
    args = ap.parse_args()
    if args.make_template:
        return make_template(args.images, args.make_template)
    if not args.labels:
        sys.exit("Give --labels labels.csv (or --make-template labels.csv to create one).")
    ref = date.fromisoformat(args.ref_date)
    items = read_labels(args.labels, args.images)
    print(f"{len(items)} labelled flyers; reference date {ref}; loading the models from {args.results} ...")
    predict = load_model(args.results, ref)
    results = run_test(items, predict)
    summary = summarize(results)
    print_summary(summary)
    save_results(args.out, summary, results)


if __name__ == "__main__":
    main()