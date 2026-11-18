#!/usr/bin/env python3
"""Test the flyer model on hand-labelled images.  
    Reports:
   1) average overall accuracy per example,  2) average accuracy per field,  3) average processing time per example.
   Also saves charts (dashboard.png) next to the numbers, and can put several runs side by side (--compare).

TO RUN:
step 1: make an empty labels file with one row per image in the folder
   python test_model.py --images my_test_flyers --make-template labels.csv
   
step 2: fill labels.csv in (Excel is fine, save as CSV UTF-8), then test
   python test_model.py --images my_test_flyers --labels labels.csv --ref-date 2026-11-10

step 3 (optional): test GPT through the TAMUS AI Chat API on the same flyers (see gpt_model.py: set TAMUS_AI_CHAT_API_KEY first,
   and run  python gpt_model.py --list  to see the model ids)
   python test_model.py --images my_test_flyers --labels labels.csv --ref-date 2026-11-10 --engine protected.gpt-4.1 --out results_gpt

step 4 (optional): chart the two runs side by side (needs matplotlib: python -m pip install matplotlib)
   python test_model.py --compare test_results results_gpt
   -> comparison.png  (use --compare-out name.png to change the file name)

Every test run also saves  dashboard.png  in its --out folder: accuracy per field, spread of per-example accuracy,
processing times, and time vs accuracy for each flyer.

HOW TO LABEL (one row per image; leave a cell blank when the flyer does not say it):
   image        file name of the flyer, e.g. flyer1.png
   title        exactly as printed on the flyer
   date         YYYY-MM-DD of the (first) day, e.g. 2026-10-29. Blank if there is only "Every Friday" / no date
   start_time   24-hour HH:MM, e.g. 7 PM -> 19:00. The start or show time, NOT the doors time. Blank if no time
   end_time     24-hour HH:MM, ONLY if the flyer prints an end time (otherwise blank: the app guesses 1 hour)
   location     venue/address exactly as printed, all lines joined with spaces
   description  NOT SCORED (too subjective). You may leave it blank or fill it in for your own reference
   contact      contact info exactly as printed (phone, email, website, @handle...), all lines joined with spaces.
                BLANK MEANS "this flyer has no contact info"
   recurring    yes if the flyer says the event repeats (every Friday, weekly, monthly...), otherwise no

--ref-date is what "today" is for flyers that print no year. Use a date shortly before the events on your flyers
(the model picks the next matching date on/after it), and label the 'date' column with the year that gives.

SCORING
   description is NOT scored for any model.
   text fields (title, location, contact): "exact" = same after ignoring capital letters and extra spaces;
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
TEXT_FIELDS = ("title", "location", "description", "contact")
FIELDS = ("title", "date", "start_time", "end_time", "location", "description", "contact", "recurring")      # order of the reports
COLUMNS = ("image",) + FIELDS
SKIP_FIELDS = ("description",)      # NOT scored: too subjective to judge.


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
        if f in SKIP_FIELDS:
            continue
        label = gt[f]
        scored = (label not in (None, "")) or f in ("description", "contact", "recurring")   # blank description/contact = "has none", blank recurring = no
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
        reader = csv.DictReader(f)
        rows = list(reader)
    header = {(h or "").strip().lower() for h in (reader.fieldnames or [])}
    if "contact" not in header:                       # an older labels file: a missing column would silently count as "no contact info"
        sys.exit(f"{csv_path} has no 'contact' column. Add one (leave a cell blank where the flyer has no contact info).")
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
        return dict(title=r["title"], location=r["location"], description=r["description"], contact=r.get("contact", ""), date=cal["start_date"],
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
    print(f"  {'field':<12}{'flyers':>8}{'exact %':>10}{'score %':>10}   (score = text similarity for title/location/contact)")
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


# ----------------------------------------------------------------------------------------------- charts
# A "run" for plotting = dict(label, summary, rows); each row = dict(name, seconds (None if crashed), overall (0..1 or nan), perfect, scores {field: 0..1})
def _pyplot():
    try:
        import matplotlib
        matplotlib.use("Agg")                                                   # draw to files only, no window needed
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        print("\n(matplotlib is not installed, so no charts were made. Install it with:  python -m pip install matplotlib)")
        return None


def _rows_from_results(results):
    return [dict(name=r["name"], seconds=r["seconds"], overall=r["overall"], perfect=r["perfect"],
                 scores={f: s for f, (_, s) in r["scores"].items()}) for r in results]


def _load_run(folder):
    """reads summary.json + per_example.csv written by an earlier test run"""
    folder = Path(folder)
    if not (folder / "summary.json").exists() or not (folder / "per_example.csv").exists():
        sys.exit(f"{folder} has no summary.json / per_example.csv. Run a test with --out {folder} first.")
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))

    def num(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return None

    rows = []
    with open(folder / "per_example.csv", newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            ov = num(r["overall_accuracy"])
            rows.append(dict(name=r["image"], seconds=num(r["seconds"]), overall=float("nan") if ov is None else ov,
                             perfect=r["perfect"] == "True",
                             scores={x: num(r[f"{x}_score"]) for x in FIELDS if x not in SKIP_FIELDS and num(r.get(f"{x}_score")) is not None}))
    for f in SKIP_FIELDS:                                                       # runs saved before description was dropped: rescore without it
        summary.get("fields", {}).pop(f, None)
    for r in rows:
        if r["scores"]:
            r["overall"] = sum(r["scores"].values()) / len(r["scores"])
            r["perfect"] = all(v >= 0.9995 for v in r["scores"].values())
    ov = [r["overall"] for r in rows if r["overall"] == r["overall"]]
    if ov:
        summary["overall_accuracy_per_example"] = 100 * statistics.mean(ov)
        summary["perfect_examples"] = 100 * sum(r["perfect"] for r in rows) / len(rows)
    return dict(label=summary.get("engine") or folder.name, summary=summary, rows=rows)


def _bar_labels(ax, bars, fmt="{:.0f}", size=7):
    for b in bars:
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()), ha="center", va="bottom",
                    fontsize=size, xytext=(0, 2), textcoords="offset points")


def plot_dashboard(run, path):
    """4 charts for ONE test run"""
    plt = _pyplot()
    if plt is None:
        return
    s, rows, label = run["summary"], run["rows"], run["label"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    ax = axes[0, 0]                                                             # accuracy per field
    names = list(s["fields"])
    x = range(len(names))
    exact = ax.bar([i - 0.2 for i in x], [s["fields"][n]["exact"] for n in names], 0.4, label="exact match %")
    score = ax.bar([i + 0.2 for i in x], [s["fields"][n]["score"] for n in names], 0.4, label="score % (similarity for text)")
    _bar_labels(ax, exact)
    _bar_labels(ax, score)
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{n}\n(n={s['fields'][n]['n']})" for n in names], fontsize=8)
    ax.set_ylim(0, 130)
    ax.set_ylabel("%")
    ax.set_title("Accuracy per field")
    ax.legend(loc="upper center", ncol=2, fontsize=8)

    ax = axes[0, 1]                                                             # spread of per-example accuracy
    acc = [100 * r["overall"] for r in rows if r["overall"] == r["overall"]]
    ax.hist(acc, bins=range(0, 110, 10), edgecolor="white")
    if acc:
        ax.axvline(statistics.mean(acc), color="k", linestyle="--", label=f"mean {statistics.mean(acc):.1f}%")
        ax.legend(fontsize=8)
    ax.set_xlabel("overall accuracy of one flyer (%)")
    ax.set_ylabel("number of flyers")
    ax.set_title("How accurate is each flyer?")

    ax = axes[1, 0]                                                             # processing time
    times = [r["seconds"] for r in rows if r["seconds"] is not None]
    ax.hist(times, bins=min(20, max(5, len(times) // 2)), edgecolor="white", color="tab:orange")
    if times:
        ax.axvline(statistics.mean(times), color="k", linestyle="--", label=f"mean {statistics.mean(times):.2f} s")
        ax.axvline(statistics.median(times), color="tab:red", linestyle=":", label=f"median {statistics.median(times):.2f} s")
        ax.legend(fontsize=8)
    ax.set_xlabel("seconds per flyer")
    ax.set_ylabel("number of flyers")
    ax.set_title("Processing time")

    ax = axes[1, 1]                                                             # time vs accuracy
    ok = [r for r in rows if r["seconds"] is not None and r["overall"] == r["overall"]]
    for perfect, color, name in ((True, "tab:green", "perfect"), (False, "tab:red", "not perfect")):
        pts = [r for r in ok if r["perfect"] == perfect]
        ax.scatter([r["seconds"] for r in pts], [100 * r["overall"] for r in pts], c=color, s=22, alpha=0.7, label=f"{name} ({len(pts)})")
    ax.set_xlabel("seconds")
    ax.set_ylabel("overall accuracy (%)")
    ax.set_ylim(-3, 103)
    ax.set_title("Each dot is one flyer")
    ax.legend(fontsize=8, loc="lower right")

    crashed = f", {s['crashed']} crashed" if s.get("crashed") else ""
    fig.suptitle(f"{label}: {s['examples']} flyers{crashed}  |  mean accuracy {s['overall_accuracy_per_example']:.1f}%  |  "
                 f"perfect {s['perfect_examples']:.1f}%  |  mean time {s['seconds']['mean']:.2f} s", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"Saved chart {path}")


def plot_compare(runs, path):
    """side-by-side charts for two or more test runs"""
    plt = _pyplot()
    if plt is None:
        return
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    n = len(runs)
    labels = [r["label"] for r in runs]

    ax = axes[0, 0]                                                             # score per field, grouped by field
    names = [f for f in FIELDS if f not in SKIP_FIELDS and any(f in r["summary"]["fields"] for r in runs)]
    w = 0.8 / n
    for k, r in enumerate(runs):
        vals = [r["summary"]["fields"].get(f, {}).get("score", 0) for f in names]
        bars = ax.bar([i + (k - (n - 1) / 2) * w for i in range(len(names))], vals, w, label=r["label"])
        _bar_labels(ax, bars, size=6)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylim(0, 130)
    ax.set_ylabel("score %")
    ax.set_title("Accuracy per field (text fields = similarity)")
    ax.legend(fontsize=8, loc="upper center", ncol=min(n, 4))

    ax = axes[0, 1]                                                             # headline numbers
    w = 0.38
    a = ax.bar([i - w / 2 for i in range(n)], [r["summary"]["overall_accuracy_per_example"] for r in runs], w, label="average accuracy per flyer")
    b = ax.bar([i + w / 2 for i in range(n)], [r["summary"]["perfect_examples"] for r in runs], w, label="flyers with every field exact")
    _bar_labels(ax, a, "{:.1f}", 9)
    _bar_labels(ax, b, "{:.1f}", 9)
    ax.set_xticks(range(n))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 130)
    ax.set_ylabel("%")
    ax.set_title("Overall accuracy")
    ax.legend(fontsize=8, loc="upper center", ncol=2)

    ax = axes[1, 0]                                                             # processing time
    data = [[x["seconds"] for x in r["rows"] if x["seconds"] is not None] or [float("nan")] for r in runs]
    ax.boxplot(data, showmeans=True, meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="k"))
    ax.set_xticks(range(1, n + 1))
    ax.set_xticklabels([f"{l}\nmean {r['summary']['seconds']['mean']:.2f} s" for l, r in zip(labels, runs)], fontsize=9)
    ax.set_ylabel("seconds per flyer")
    if all(min(d) > 0 for d in data) and max(max(d) for d in data) / max(min(min(d) for d in data), 1e-9) > 30:
        ax.set_yscale("log")                                                    # a local model vs an API can differ by 100x
    ax.set_title("Processing time (box = middle half, diamond = mean)")

    ax = axes[1, 1]
    if n == 2:                                                                  # flyer by flyer
        by_name = [{x["name"]: x for x in r["rows"]} for r in runs]
        common = [k for k in by_name[0] if k in by_name[1] and by_name[0][k]["overall"] == by_name[0][k]["overall"]
                  and by_name[1][k]["overall"] == by_name[1][k]["overall"]]
        xs = [100 * by_name[0][k]["overall"] for k in common]
        ys = [100 * by_name[1][k]["overall"] for k in common]
        ax.scatter(xs, ys, s=22, alpha=0.6)
        ax.plot([0, 100], [0, 100], "k--", linewidth=1)
        ax.set_xlim(-3, 103)
        ax.set_ylim(-3, 103)
        ax.set_xlabel(f"{labels[0]}: accuracy on this flyer (%)")
        ax.set_ylabel(f"{labels[1]}: accuracy on this flyer (%)")
        win0 = sum(a > b for a, b in zip(xs, ys))
        win1 = sum(b > a for a, b in zip(xs, ys))
        ax.set_title(f"Flyer by flyer: {labels[0]} better on {win0}, {labels[1]} better on {win1}, tied on {len(xs) - win0 - win1}")
        ax.title.set_fontsize(9)
    else:
        bars = ax.bar(range(n), [r["summary"]["seconds"]["mean"] for r in runs])
        _bar_labels(ax, bars, "{:.2f}", 9)
        ax.set_xticks(range(n))
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel("mean seconds per flyer")
        ax.set_title("Mean processing time")

    fig.suptitle("Comparison: " + "  vs  ".join(f"{r['label']} ({r['summary']['examples']} flyers)" for r in runs), fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"Saved chart {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", help="folder with the test flyers")
    ap.add_argument("--labels", help="the hand-labelled CSV")
    ap.add_argument("--make-template", metavar="CSV", help="write an empty labels file for the images and stop")
    ap.add_argument("--ref-date", default=date.today().isoformat(), help="what 'today' is for flyers with no year (YYYY-MM-DD)")
    ap.add_argument("--results", type=Path, default=HERE / "results", help="folder with det.pt, ocr.pt, tagger.pt, charset.json")
    ap.add_argument("--engine", default="mine", help="'mine' = your trained model, or a model id from the TAMUS AI Chat API, e.g. protected.gpt-4.1 (needs TAMUS_AI_CHAT_API_KEY)")
    ap.add_argument("--out", default="test_results")
    ap.add_argument("--compare", nargs="+", metavar="OUT_DIR", help="don't test anything: chart earlier runs (their --out folders) side by side")
    ap.add_argument("--compare-out", default="comparison.png", help="file name for the --compare chart")
    args = ap.parse_args()
    if args.compare:
        return plot_compare([_load_run(d) for d in args.compare], args.compare_out)
    if not args.images:
        sys.exit("Give --images my_test_flyers (or --compare out_dir1 out_dir2 to chart earlier runs).")
    if args.make_template:
        return make_template(args.images, args.make_template)
    if not args.labels:
        sys.exit("Give --labels labels.csv (or --make-template labels.csv to create one).")
    ref = date.fromisoformat(args.ref_date)
    items = read_labels(args.labels, args.images)
    if args.engine == "mine":
        print(f"{len(items)} labelled flyers; reference date {ref}; loading the models from {args.results} ...")
        predict = load_model(args.results, ref)
    else:
        print(f"{len(items)} labelled flyers; reference date {ref}; using model {args.engine} through the TAMUS AI Chat API ...")
        from gpt_model import load_gpt_model
        predict = load_gpt_model(args.engine, ref)
    results = run_test(items, predict)
    summary = summarize(results)
    summary["engine"] = args.engine
    print_summary(summary)
    save_results(args.out, summary, results)
    plot_dashboard(dict(label=args.engine, summary=summary, rows=_rows_from_results(results)), Path(args.out) / "dashboard.png")


if __name__ == "__main__":
    main()


# #!/usr/bin/env python3
# """Test the flyer model on hand-labelled images.  
#     Reports:
#    1) average overall accuracy per example,  2) average accuracy per field,  3) average processing time per example.
#    Also saves charts (dashboard.png) next to the numbers, and can put several runs side by side (--compare).

# TO RUN:
# step 1: make an empty labels file with one row per image in the folder
#    python test_model.py --images my_test_flyers --make-template labels.csv
   
# step 2: fill labels.csv in (Excel is fine, save as CSV UTF-8), then test
#    python test_model.py --images my_test_flyers --labels labels.csv --ref-date 2026-11-10

# step 3 (optional): test GPT through the TAMUS AI Chat API on the same flyers (see gpt_model.py: set TAMUS_AI_CHAT_API_KEY first,
#    and run  python gpt_model.py --list  to see the model ids)
#    python test_model.py --images my_test_flyers --labels labels.csv --ref-date 2026-11-10 --engine protected.gpt-4.1 --out results_gpt

# step 4 (optional): chart the two runs side by side (needs matplotlib: python -m pip install matplotlib)
#    python test_model.py --compare test_results results_gpt
#    -> comparison.png  (use --compare-out name.png to change the file name)

# Every test run also saves  dashboard.png  in its --out folder: accuracy per field, spread of per-example accuracy,
# processing times, and time vs accuracy for each flyer.

# HOW TO LABEL (one row per image; leave a cell blank when the flyer does not say it):
#    image        file name of the flyer, e.g. flyer1.png
#    title        exactly as printed on the flyer
#    date         YYYY-MM-DD of the (first) day, e.g. 2026-10-29. Blank if there is only "Every Friday" / no date
#    start_time   24-hour HH:MM, e.g. 7 PM -> 19:00. The start or show time, NOT the doors time. Blank if no time
#    end_time     24-hour HH:MM, ONLY if the flyer prints an end time (otherwise blank: the app guesses 1 hour)
#    location     venue/address exactly as printed, all lines joined with spaces
#    description  exactly as printed, one line. BLANK MEANS "this flyer has no description"
#    contact      contact info exactly as printed (phone, email, website, @handle...), all lines joined with spaces.
#                 BLANK MEANS "this flyer has no contact info"
#    recurring    yes if the flyer says the event repeats (every Friday, weekly, monthly...), otherwise no

# --ref-date is what "today" is for flyers that print no year. Use a date shortly before the events on your flyers
# (the model picks the next matching date on/after it), and label the 'date' column with the year that gives.

# SCORING
#    text fields (title, location, description, contact): "exact" = same after ignoring capital letters and extra spaces;
#        "similarity" = share of characters that match (so one typo costs a little, not everything)
#    date, start_time, end_time, recurring: right or wrong
#    overall accuracy of one example = the average of its field scores (text fields use similarity)
#    "perfect example" = every labelled field exactly right
#    processing time = from the image file to the final calendar fields, model already loaded (one untimed warm-up first)
# """
# import argparse
# import csv
# import json
# import re
# import statistics
# import sys
# import time
# from datetime import date
# from pathlib import Path

# HERE = Path(__file__).resolve().parent
# sys.path.insert(0, str(HERE))

# IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".webp"}
# TEXT_FIELDS = ("title", "location", "description", "contact")
# FIELDS = ("title", "date", "start_time", "end_time", "location", "description", "contact", "recurring")      # order of the reports
# COLUMNS = ("image",) + FIELDS


# # ----------------------------------------------------------------------------------------------- scoring helpers
# def norm(s):
#     s = (s or "").casefold()
#     for a, b in (("–", "-"), ("—", "-"), ("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"')):
#         s = s.replace(a, b)
#     return re.sub(r"\s+", " ", s).strip()


# def edit_distance(a, b):
#     prev = list(range(len(b) + 1))
#     for i, ca in enumerate(a, 1):
#         cur = [i]
#         for j, cb in enumerate(b, 1):
#             cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
#         prev = cur
#     return prev[-1]


# def similarity(a, b):
#     """1.0 = same text, 0.0 = nothing in common"""
#     a, b = norm(a), norm(b)
#     if not a and not b:
#         return 1.0
#     return max(0.0, 1.0 - edit_distance(a, b) / max(len(a), len(b)))


# def score_example(gt, pred):
#     """-> {field: (exact: bool, score 0..1)} for the fields that are labelled on this flyer.
#     pred = None (the model crashed) scores every labelled field 0."""
#     scores = {}
#     for f in FIELDS:
#         label = gt[f]
#         scored = (label not in (None, "")) or f in ("description", "contact", "recurring")   # blank description/contact = "has none", blank recurring = no
#         if not scored:
#             continue
#         if pred is None:
#             scores[f] = (False, 0.0)
#         elif f in TEXT_FIELDS:
#             scores[f] = (norm(label) == norm(pred[f]), similarity(label, pred[f]))
#         elif f == "recurring":
#             ok = bool(label) == bool(pred[f])
#             scores[f] = (ok, float(ok))
#         else:
#             ok = label == pred[f]
#             scores[f] = (ok, float(ok))
#     return scores


# # ----------------------------------------------------------------------------------------------- labels file
# def make_template(images_dir, out_csv):
#     names = sorted(p.name for p in Path(images_dir).iterdir() if p.suffix.lower() in IMAGE_TYPES)
#     if not names:
#         sys.exit(f"No images (png/jpg/webp) found in {images_dir}")
#     with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:           # utf-8-sig: Excel opens it correctly
#         w = csv.writer(f)
#         w.writerow(COLUMNS)
#         for n in names:
#             w.writerow([n] + [""] * len(FIELDS))
#     print(f"Wrote {out_csv} with {len(names)} rows. Fill it in (see the top of this file for how), then run the test.")


# def read_labels(csv_path, images_dir):
#     items, problems = [], []
#     with open(csv_path, newline="", encoding="utf-8-sig") as f:
#         reader = csv.DictReader(f)
#         rows = list(reader)
#     header = {(h or "").strip().lower() for h in (reader.fieldnames or [])}
#     if "contact" not in header:                       # an older labels file: a missing column would silently count as "no contact info"
#         sys.exit(f"{csv_path} has no 'contact' column. Add one (leave a cell blank where the flyer has no contact info).")
#     for n, row in enumerate(rows, 2):                                          # row 1 is the header
#         row = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
#         if "start_date" in row and "date" not in row:
#             row["date"] = row["start_date"]
#         name = row.get("image", "")
#         if not name:
#             continue
#         path = Path(images_dir) / name
#         if not path.exists():
#             problems.append(f"row {n}: image {name!r} not found in {images_dir}")
#         if row.get("date") and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", row["date"]):
#             problems.append(f"row {n}: date {row['date']!r} must look like 2026-10-29")
#         for t in ("start_time", "end_time"):
#             if row.get(t) and not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", row[t]):
#                 problems.append(f"row {n}: {t} {row[t]!r} must be 24-hour HH:MM, like 19:00")
#         rec = row.get("recurring", "").lower()
#         if rec not in ("", "yes", "no", "y", "n", "true", "false", "1", "0"):
#             problems.append(f"row {n}: recurring {row['recurring']!r} must be yes or no")
#         items.append(dict(image=str(path), name=name, recurring=rec in ("yes", "y", "true", "1"),
#                           **{f: (row.get(f) or None) if f not in TEXT_FIELDS else row.get(f, "") for f in FIELDS if f != "recurring"}))
#     if problems:
#         sys.exit("Please fix the labels file:\n  " + "\n  ".join(problems))
#     if not items:
#         sys.exit("The labels file has no rows.")
#     return items


# # ----------------------------------------------------------------------------------------------- the model
# def load_model(results_dir, ref):
#     """-> predict(path) = the fields the app would use for that flyer"""
#     from Flyer_Calendar import normalize_calendar
#     from Flyer_Classification import FlyerExtractor
#     extractor = FlyerExtractor(str(results_dir))

#     def predict(path):
#         r = extractor(str(path))                                              # detector -> recognizer -> tagger -> text fields
#         cal = normalize_calendar(r["date"], r["time"], r["recurrence"], ref=ref)
#         return dict(title=r["title"], location=r["location"], description=r["description"], contact=r.get("contact", ""), date=cal["start_date"],
#                     start_time=cal["start_time"], end_time=None if cal["end_time_guessed"] else cal["end_time"],
#                     recurring=bool(r["recurrence"]["is_recurring"]), raw_date=r["date"], raw_time=r["time"])
#     return predict


# # ----------------------------------------------------------------------------------------------- running + reporting
# def run_test(items, predict, log=print):
#     """runs every flyer through predict() and returns one result dict per flyer"""
#     try:                                                                       # untimed warm-up: the first call is always slower
#         predict(items[0]["image"])
#     except Exception:
#         pass
#     results = []
#     for i, gt in enumerate(items, 1):
#         t0 = time.perf_counter()
#         try:
#             pred, err = predict(gt["image"]), None
#         except Exception as e:
#             pred, err = None, repr(e)[:150]
#         seconds = time.perf_counter() - t0
#         scores = score_example(gt, pred)
#         overall = sum(s for _, s in scores.values()) / len(scores) if scores else float("nan")
#         perfect = bool(scores) and all(ok for ok, _ in scores.values())
#         results.append(dict(name=gt["name"], seconds=None if err else seconds, error=err, pred=pred, scores=scores, overall=overall, perfect=perfect))
#         status = f"ERROR {err}" if err else f"overall {100 * overall:5.1f}%" + ("  perfect" if perfect else "")
#         log(f"[{i:>3}/{len(items)}] {gt['name']:<34} {'' if err else f'{seconds:5.2f} s  '}{status}")
#         for f, (ok, s) in scores.items():
#             if not ok and pred is not None:
#                 shown = f"similarity {100 * s:.0f}%" if f in TEXT_FIELDS and s > 0 else "WRONG"
#                 log(f"        {f:<11} {shown:<16} expected {str(gt[f])[:60]!r}  got {str(pred[f])[:60]!r}")
#     return results


# def summarize(results):
#     fields = {}
#     for f in FIELDS:
#         sc = [r["scores"][f] for r in results if f in r["scores"]]
#         if sc:
#             fields[f] = dict(n=len(sc), exact=100 * sum(ok for ok, _ in sc) / len(sc), score=100 * sum(s for _, s in sc) / len(sc))
#     times = [r["seconds"] for r in results if r["seconds"] is not None]
#     overall = [r["overall"] for r in results if r["overall"] == r["overall"]]
#     return dict(
#         examples=len(results), crashed=sum(r["error"] is not None for r in results),
#         overall_accuracy_per_example=100 * statistics.mean(overall) if overall else float("nan"),
#         perfect_examples=100 * sum(r["perfect"] for r in results) / len(results),
#         fields=fields,
#         seconds=dict(mean=statistics.mean(times) if times else float("nan"), median=statistics.median(times) if times else float("nan"),
#                      fastest=min(times) if times else float("nan"), slowest=max(times) if times else float("nan"), total=sum(times)))


# def print_summary(s):
#     print("\n" + "=" * 70)
#     print(f"RESULTS on {s['examples']} labelled flyers" + (f"  ({s['crashed']} crashed and count as wrong)" if s["crashed"] else ""))
#     print("=" * 70)
#     print(f"Average overall accuracy per example : {s['overall_accuracy_per_example']:6.2f} %   (average of each flyer's field scores)")
#     print(f"Examples with EVERY field exactly right: {s['perfect_examples']:5.2f} %")
#     print("\nAverage accuracy per field (only flyers where that field is labelled):")
#     print(f"  {'field':<12}{'flyers':>8}{'exact %':>10}{'score %':>10}   (score = text similarity for title/location/description)")
#     print("  " + "-" * 56)
#     for f, v in s["fields"].items():
#         print(f"  {f:<12}{v['n']:>8}{v['exact']:>10.1f}{v['score']:>10.1f}")
#     t = s["seconds"]
#     print(f"\nAverage processing time per example   : {t['mean']:.2f} s   (median {t['median']:.2f}, fastest {t['fastest']:.2f}, slowest {t['slowest']:.2f}, total {t['total']:.1f})")


# def save_results(out_dir, summary, results):
#     out = Path(out_dir)
#     out.mkdir(parents=True, exist_ok=True)
#     (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
#     with open(out / "per_example.csv", "w", newline="", encoding="utf-8-sig") as f:
#         w = csv.writer(f)
#         w.writerow(["image", "seconds", "overall_accuracy", "perfect"] + [f"{x}_score" for x in FIELDS] + ["pred_" + x for x in FIELDS] + ["raw_date_read", "raw_time_read", "error"])
#         for r in results:
#             p = r["pred"] or {}
#             w.writerow([r["name"], r["seconds"], round(r["overall"], 4), r["perfect"]] + [round(r["scores"][x][1], 3) if x in r["scores"] else "" for x in FIELDS]
#                        + [p.get(x, "") for x in FIELDS] + [p.get("raw_date", ""), p.get("raw_time", ""), r["error"] or ""])
#     print(f"\nSaved summary.json and per_example.csv in {out}/")


# # ----------------------------------------------------------------------------------------------- charts
# # A "run" for plotting = dict(label, summary, rows); each row = dict(name, seconds (None if crashed), overall (0..1 or nan), perfect, scores {field: 0..1})
# def _pyplot():
#     try:
#         import matplotlib
#         matplotlib.use("Agg")                                                   # draw to files only, no window needed
#         import matplotlib.pyplot as plt
#         return plt
#     except ImportError:
#         print("\n(matplotlib is not installed, so no charts were made. Install it with:  python -m pip install matplotlib)")
#         return None


# def _rows_from_results(results):
#     return [dict(name=r["name"], seconds=r["seconds"], overall=r["overall"], perfect=r["perfect"],
#                  scores={f: s for f, (_, s) in r["scores"].items()}) for r in results]


# def _load_run(folder):
#     """reads summary.json + per_example.csv written by an earlier test run"""
#     folder = Path(folder)
#     if not (folder / "summary.json").exists() or not (folder / "per_example.csv").exists():
#         sys.exit(f"{folder} has no summary.json / per_example.csv. Run a test with --out {folder} first.")
#     summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))

#     def num(x):
#         try:
#             return float(x)
#         except (TypeError, ValueError):
#             return None

#     rows = []
#     with open(folder / "per_example.csv", newline="", encoding="utf-8-sig") as f:
#         for r in csv.DictReader(f):
#             ov = num(r["overall_accuracy"])
#             rows.append(dict(name=r["image"], seconds=num(r["seconds"]), overall=float("nan") if ov is None else ov,
#                              perfect=r["perfect"] == "True",
#                              scores={x: num(r[f"{x}_score"]) for x in FIELDS if num(r.get(f"{x}_score")) is not None}))
#     return dict(label=summary.get("engine") or folder.name, summary=summary, rows=rows)


# def _bar_labels(ax, bars, fmt="{:.0f}", size=7):
#     for b in bars:
#         ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()), ha="center", va="bottom",
#                     fontsize=size, xytext=(0, 2), textcoords="offset points")


# def plot_dashboard(run, path):
#     """4 charts for ONE test run"""
#     plt = _pyplot()
#     if plt is None:
#         return
#     s, rows, label = run["summary"], run["rows"], run["label"]
#     fig, axes = plt.subplots(2, 2, figsize=(14, 9))
#     ax = axes[0, 0]                                                             # accuracy per field
#     names = list(s["fields"])
#     x = range(len(names))
#     exact = ax.bar([i - 0.2 for i in x], [s["fields"][n]["exact"] for n in names], 0.4, label="exact match %")
#     score = ax.bar([i + 0.2 for i in x], [s["fields"][n]["score"] for n in names], 0.4, label="score % (similarity for text)")
#     _bar_labels(ax, exact)
#     _bar_labels(ax, score)
#     ax.set_xticks(list(x))
#     ax.set_xticklabels([f"{n}\n(n={s['fields'][n]['n']})" for n in names], fontsize=8)
#     ax.set_ylim(0, 130)
#     ax.set_ylabel("%")
#     ax.set_title("Accuracy per field")
#     ax.legend(loc="upper center", ncol=2, fontsize=8)

#     ax = axes[0, 1]                                                             # spread of per-example accuracy
#     acc = [100 * r["overall"] for r in rows if r["overall"] == r["overall"]]
#     ax.hist(acc, bins=range(0, 110, 10), edgecolor="white")
#     if acc:
#         ax.axvline(statistics.mean(acc), color="k", linestyle="--", label=f"mean {statistics.mean(acc):.1f}%")
#         ax.legend(fontsize=8)
#     ax.set_xlabel("overall accuracy of one flyer (%)")
#     ax.set_ylabel("number of flyers")
#     ax.set_title("How accurate is each flyer?")

#     ax = axes[1, 0]                                                             # processing time
#     times = [r["seconds"] for r in rows if r["seconds"] is not None]
#     ax.hist(times, bins=min(20, max(5, len(times) // 2)), edgecolor="white", color="tab:orange")
#     if times:
#         ax.axvline(statistics.mean(times), color="k", linestyle="--", label=f"mean {statistics.mean(times):.2f} s")
#         ax.axvline(statistics.median(times), color="tab:red", linestyle=":", label=f"median {statistics.median(times):.2f} s")
#         ax.legend(fontsize=8)
#     ax.set_xlabel("seconds per flyer")
#     ax.set_ylabel("number of flyers")
#     ax.set_title("Processing time")

#     ax = axes[1, 1]                                                             # time vs accuracy
#     ok = [r for r in rows if r["seconds"] is not None and r["overall"] == r["overall"]]
#     for perfect, color, name in ((True, "tab:green", "perfect"), (False, "tab:red", "not perfect")):
#         pts = [r for r in ok if r["perfect"] == perfect]
#         ax.scatter([r["seconds"] for r in pts], [100 * r["overall"] for r in pts], c=color, s=22, alpha=0.7, label=f"{name} ({len(pts)})")
#     ax.set_xlabel("seconds")
#     ax.set_ylabel("overall accuracy (%)")
#     ax.set_ylim(-3, 103)
#     ax.set_title("Each dot is one flyer")
#     ax.legend(fontsize=8, loc="lower right")

#     crashed = f", {s['crashed']} crashed" if s.get("crashed") else ""
#     fig.suptitle(f"{label}: {s['examples']} flyers{crashed}  |  mean accuracy {s['overall_accuracy_per_example']:.1f}%  |  "
#                  f"perfect {s['perfect_examples']:.1f}%  |  mean time {s['seconds']['mean']:.2f} s", fontsize=12)
#     fig.tight_layout(rect=(0, 0, 1, 0.96))
#     fig.savefig(path, dpi=130)
#     plt.close(fig)
#     print(f"Saved chart {path}")


# def plot_compare(runs, path):
#     """side-by-side charts for two or more test runs"""
#     plt = _pyplot()
#     if plt is None:
#         return
#     fig, axes = plt.subplots(2, 2, figsize=(14, 9))
#     n = len(runs)
#     labels = [r["label"] for r in runs]

#     ax = axes[0, 0]                                                             # score per field, grouped by field
#     names = [f for f in FIELDS if any(f in r["summary"]["fields"] for r in runs)]
#     w = 0.8 / n
#     for k, r in enumerate(runs):
#         vals = [r["summary"]["fields"].get(f, {}).get("score", 0) for f in names]
#         bars = ax.bar([i + (k - (n - 1) / 2) * w for i in range(len(names))], vals, w, label=r["label"])
#         _bar_labels(ax, bars, size=6)
#     ax.set_xticks(range(len(names)))
#     ax.set_xticklabels(names, fontsize=8)
#     ax.set_ylim(0, 130)
#     ax.set_ylabel("score %")
#     ax.set_title("Accuracy per field (text fields = similarity)")
#     ax.legend(fontsize=8, loc="upper center", ncol=min(n, 4))

#     ax = axes[0, 1]                                                             # headline numbers
#     w = 0.38
#     a = ax.bar([i - w / 2 for i in range(n)], [r["summary"]["overall_accuracy_per_example"] for r in runs], w, label="average accuracy per flyer")
#     b = ax.bar([i + w / 2 for i in range(n)], [r["summary"]["perfect_examples"] for r in runs], w, label="flyers with every field exact")
#     _bar_labels(ax, a, "{:.1f}", 9)
#     _bar_labels(ax, b, "{:.1f}", 9)
#     ax.set_xticks(range(n))
#     ax.set_xticklabels(labels, fontsize=9)
#     ax.set_ylim(0, 130)
#     ax.set_ylabel("%")
#     ax.set_title("Overall accuracy")
#     ax.legend(fontsize=8, loc="upper center", ncol=2)

#     ax = axes[1, 0]                                                             # processing time
#     data = [[x["seconds"] for x in r["rows"] if x["seconds"] is not None] or [float("nan")] for r in runs]
#     ax.boxplot(data, showmeans=True, meanprops=dict(marker="D", markerfacecolor="white", markeredgecolor="k"))
#     ax.set_xticks(range(1, n + 1))
#     ax.set_xticklabels([f"{l}\nmean {r['summary']['seconds']['mean']:.2f} s" for l, r in zip(labels, runs)], fontsize=9)
#     ax.set_ylabel("seconds per flyer")
#     if all(min(d) > 0 for d in data) and max(max(d) for d in data) / max(min(min(d) for d in data), 1e-9) > 30:
#         ax.set_yscale("log")                                                    # a local model vs an API can differ by 100x
#     ax.set_title("Processing time (box = middle half, diamond = mean)")

#     ax = axes[1, 1]
#     if n == 2:                                                                  # flyer by flyer
#         by_name = [{x["name"]: x for x in r["rows"]} for r in runs]
#         common = [k for k in by_name[0] if k in by_name[1] and by_name[0][k]["overall"] == by_name[0][k]["overall"]
#                   and by_name[1][k]["overall"] == by_name[1][k]["overall"]]
#         xs = [100 * by_name[0][k]["overall"] for k in common]
#         ys = [100 * by_name[1][k]["overall"] for k in common]
#         ax.scatter(xs, ys, s=22, alpha=0.6)
#         ax.plot([0, 100], [0, 100], "k--", linewidth=1)
#         ax.set_xlim(-3, 103)
#         ax.set_ylim(-3, 103)
#         ax.set_xlabel(f"{labels[0]}: accuracy on this flyer (%)")
#         ax.set_ylabel(f"{labels[1]}: accuracy on this flyer (%)")
#         win0 = sum(a > b for a, b in zip(xs, ys))
#         win1 = sum(b > a for a, b in zip(xs, ys))
#         ax.set_title(f"Flyer by flyer: {labels[0]} better on {win0}, {labels[1]} better on {win1}, tied on {len(xs) - win0 - win1}")
#         ax.title.set_fontsize(9)
#     else:
#         bars = ax.bar(range(n), [r["summary"]["seconds"]["mean"] for r in runs])
#         _bar_labels(ax, bars, "{:.2f}", 9)
#         ax.set_xticks(range(n))
#         ax.set_xticklabels(labels, fontsize=9)
#         ax.set_ylabel("mean seconds per flyer")
#         ax.set_title("Mean processing time")

#     fig.suptitle("Comparison: " + "  vs  ".join(f"{r['label']} ({r['summary']['examples']} flyers)" for r in runs), fontsize=12)
#     fig.tight_layout(rect=(0, 0, 1, 0.96))
#     fig.savefig(path, dpi=130)
#     plt.close(fig)
#     print(f"Saved chart {path}")


# def main():
#     ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
#     ap.add_argument("--images", help="folder with the test flyers")
#     ap.add_argument("--labels", help="the hand-labelled CSV")
#     ap.add_argument("--make-template", metavar="CSV", help="write an empty labels file for the images and stop")
#     ap.add_argument("--ref-date", default=date.today().isoformat(), help="what 'today' is for flyers with no year (YYYY-MM-DD)")
#     ap.add_argument("--results", type=Path, default=HERE / "results", help="folder with det.pt, ocr.pt, tagger.pt, charset.json")
#     ap.add_argument("--engine", default="mine", help="'mine' = your trained model, or a model id from the TAMUS AI Chat API, e.g. protected.gpt-4.1 (needs TAMUS_AI_CHAT_API_KEY)")
#     ap.add_argument("--out", default="test_results")
#     ap.add_argument("--compare", nargs="+", metavar="OUT_DIR", help="don't test anything: chart earlier runs (their --out folders) side by side")
#     ap.add_argument("--compare-out", default="comparison.png", help="file name for the --compare chart")
#     args = ap.parse_args()
#     if args.compare:
#         return plot_compare([_load_run(d) for d in args.compare], args.compare_out)
#     if not args.images:
#         sys.exit("Give --images my_test_flyers (or --compare out_dir1 out_dir2 to chart earlier runs).")
#     if args.make_template:
#         return make_template(args.images, args.make_template)
#     if not args.labels:
#         sys.exit("Give --labels labels.csv (or --make-template labels.csv to create one).")
#     ref = date.fromisoformat(args.ref_date)
#     items = read_labels(args.labels, args.images)
#     if args.engine == "mine":
#         print(f"{len(items)} labelled flyers; reference date {ref}; loading the models from {args.results} ...")
#         predict = load_model(args.results, ref)
#     else:
#         print(f"{len(items)} labelled flyers; reference date {ref}; using model {args.engine} through the TAMUS AI Chat API ...")
#         from gpt_model import load_gpt_model
#         predict = load_gpt_model(args.engine, ref)
#     results = run_test(items, predict)
#     summary = summarize(results)
#     summary["engine"] = args.engine
#     print_summary(summary)
#     save_results(args.out, summary, results)
#     plot_dashboard(dict(label=args.engine, summary=summary, rows=_rows_from_results(results)), Path(args.out) / "dashboard.png")


# if __name__ == "__main__":
#     main()