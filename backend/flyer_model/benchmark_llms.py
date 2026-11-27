#!/usr/bin/env python3
"""Benchmark several LLMs (through the TAMUS AI Chat API) against Calendar Helper on the same labelled flyers.

Same image set, same labels, same prompt and same scoring as before (the scoring and the labels-file reader are imported
from test_model.py, so nothing is re-implemented). "description" is NOT scored for any model (SKIP_FIELDS in test_model.py).
For every model it also records token usage and turns it into a dollar cost.

SETUP (PowerShell):
    $env:TAMUS_AI_CHAT_API_KEY = "YOUR_API_KEY_HERE"
    $env:TAMUS_AI_CHAT_API_ENDPOINT = "https://chat-api.tamu.ai"
    python -m pip install requests matplotlib

STEP 1  test Calendar Helper exactly as before (test_model.py is unchanged):
    python test_model.py --images my_test_flyers --labels labels.csv --ref-date 2026-11-10 --out test_results

STEP 2  check which model ids your key can use (the ids in MODELS below must match):
    python benchmark_llms.py --list-models

STEP 3  cheap smoke test on 3 flyers (look at the cost per flyer it prints):
    python benchmark_llms.py --images my_test_flyers --labels labels.csv --ref-date 2026-11-10 --limit 3 --out smoke

STEP 4  the real run (all LLMs + Calendar Helper, tables and charts):
    python benchmark_llms.py --images my_test_flyers --labels labels.csv --ref-date 2026-11-10 --our-model-dir test_results

OTHER OPTIONS
    --only haiku,gpt-5.4        run only the models whose name contains one of these words
    --workers 4                 run several models at the same time (faster; each model still goes flyer by flyer)
    --reuse                     don't call a model again if its results are already in --out (saves money; also rebuilds
                                the charts after you edit prices or SKIP_FIELDS, because cost and scores are recomputed on load)

OUTPUT (in --out, default benchmark_results/):
    <model>/per_example.csv     one row per flyer: seconds, scores, predictions, input/output tokens
    benchmark_summary.csv       one row per model: accuracy, time, tokens, cost
    benchmark_overview.png      accuracy, per-field heatmap, time and cost for every model
    benchmark_tradeoffs.png     accuracy vs cost and accuracy vs time

COST = input_tokens * input_price / 1,000,000 + output_tokens * output_price / 1,000,000, with the token counts the API
reports for each call (the image is part of the input tokens; "thinking" tokens of reasoning models count as output tokens).
Calendar Helper runs locally, so its cost is shown as $0.
"""
import argparse
import base64
import csv
import json
import math
import mimetypes
import os
import random
import re
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from functools import lru_cache
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_model as T                                                            # scoring + labels reader: the SAME tests as for Calendar Helper

# ----------------------------------------------------------------------------------------------- settings you may edit
SKIP_FIELDS = T.SKIP_FIELDS                         # fields left out of the scoring: set in test_model.py, so both scripts always agree
SCORED_FIELDS = tuple(f for f in T.FIELDS if f not in SKIP_FIELDS)
OUR_LABEL = "Calendar Helper"

# label shown in the charts, API id, price in $ per 1M tokens (input, output) from your organization's price list
MODELS = [
    dict(label="Claude Haiku 4.5",     id="protected.Claude-Haiku-4.5",       in_price=1.00,  out_price=5.00,  family="Claude"),
    dict(label="Claude Sonnet 4.6",    id="protected.Claude Sonnet 4.6",      in_price=3.00,  out_price=15.00, family="Claude"),
    dict(label="Claude Opus 4.8",      id="protected.Claude Opus 4.8",        in_price=5.00,  out_price=25.00, family="Claude"),
    dict(label="Gemini 3.1 Flash Lite", id="protected.gemini-3.1-flash-lite", in_price=0.275, out_price=1.65,  family="Gemini"),
    dict(label="GPT-5.4 mini",         id="protected.gpt-5.4-mini",           in_price=0.75,  out_price=4.50,  family="GPT"),
    dict(label="GPT-5.6 Luna",         id="protected.gpt-5.6-luna",           in_price=0.20,  out_price=1.20,  family="GPT"),
    dict(label="Llama 3.2",            id="protected.llama3.2",               in_price=1.00,  out_price=3.00,  family="Llama"),
]
FAMILY_COLORS = {"Claude": "#d97757", "Gemini": "#4285f4", "GPT": "#10a37f", "Llama": "#8e5cd9", "Ours": "#222222"}

PROMPT = """You are reading an event flyer image to create a calendar event.
Today's reference date is {ref} (use it only for flyers that print no year: choose the next matching date on or after it).

Return ONLY a JSON object (no markdown, no commentary) with exactly these keys:
{{
  "title": string,        // event title exactly as printed
  "date": string|null,    // YYYY-MM-DD of the first day; null if the flyer has no specific date (e.g. only "Every Friday")
  "start_time": string|null,  // 24-hour HH:MM. The start/show time, NOT the doors time. null if no time
  "end_time": string|null,    // 24-hour HH:MM ONLY if an end time is printed, otherwise null (do not guess)
  "location": string,     // venue/address exactly as printed, all lines joined with spaces; "" if none
  "description": string,  // description text exactly as printed, on one line; "" if the flyer has none
  "contact": string,      // phone/email/website/@handle exactly as printed, joined with spaces; "" if none
  "recurring": boolean,   // true if the flyer says the event repeats (every Friday, weekly, monthly...)
  "raw_date": string,     // the date text as printed ("" if none)
  "raw_time": string      // the time text as printed ("" if none)
}}
Copy text exactly as printed. Do not invent information that is not on the flyer."""


# ----------------------------------------------------------------------------------------------- API helpers
def api_cfg():
    key = os.environ.get("TAMUS_AI_CHAT_API_KEY")
    if not key:
        sys.exit('Set TAMUS_AI_CHAT_API_KEY first ($env:TAMUS_AI_CHAT_API_KEY = "..." in PowerShell).')
    return key, os.environ.get("TAMUS_AI_CHAT_API_ENDPOINT", "https://chat-api.tamu.ai").rstrip("/")


def available_models(key, base):
    """ids your key can use, or None if the list can't be fetched"""
    try:
        r = requests.get(f"{base}/api/models", headers={"Authorization": f"Bearer {key}"}, timeout=60)
        r.raise_for_status()
        data = r.json()
        items = data.get("data", data) if isinstance(data, dict) else data
        return [m["id"] if isinstance(m, dict) else str(m) for m in items if (isinstance(m, dict) and "id" in m) or isinstance(m, str)]
    except Exception as e:
        print(f"(could not fetch the model list: {e!r}; using the ids exactly as written in MODELS)")
        return None


def _idkey(s):
    return re.sub(r"[\s_]+", "-", s.strip().lower())


def resolve_ids(models, available):
    """checks each configured id against the real list; tolerates spaces vs hyphens and capital letters"""
    if available is None:
        return list(models)
    by_key = {_idkey(a): a for a in available}
    ok = []
    for m in models:
        if m["id"] in available:
            ok.append(m)
        elif _idkey(m["id"]) in by_key:
            real = by_key[_idkey(m["id"])]
            print(f"  note: {m['label']}: using id {real!r} (you wrote {m['id']!r})")
            ok.append(dict(m, id=real))
        else:
            word = re.findall(r"[a-z]+", m["id"].lower().split(".", 1)[-1])[0]
            similar = [a for a in available if word in a.lower()][:8]
            print(f"  WARNING: {m['label']}: id {m['id']!r} is not in your model list, skipping it. Similar ids: {similar or 'none'}")
    return ok


@lru_cache(maxsize=None)
def data_url(path):
    mime = mimetypes.guess_type(str(path))[0] or "image/png"
    return f"data:{mime};base64," + base64.b64encode(Path(path).read_bytes()).decode()


def query(session, base, key, model, prompt, image_path, state):
    """one chat completion -> (text, usage dict). Retries rate limits / server errors; drops 'temperature' for models that refuse it."""
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    attempt = 0
    while True:
        body = {"model": model, "stream": False,
                "messages": [{"role": "user", "content": [{"type": "text", "text": prompt},
                                                          {"type": "image_url", "image_url": {"url": data_url(image_path)}}]}]}
        if state["temperature"] is not None:
            body["temperature"] = state["temperature"]
        r = session.post(f"{base}/api/chat/completions", headers=headers, json=body, timeout=300)
        if r.status_code == 400 and "temperature" in body and "temperature" in r.text.lower():
            state["temperature"] = None                                           # e.g. some GPT-5 models only accept the default
            continue
        if r.status_code in (429, 500, 502, 503, 504) and attempt < 3:
            attempt += 1
            time.sleep(2 ** attempt)
            continue
        if not r.ok:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
        j = r.json()
        content = j["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        return content or "", (j.get("usage") or {})


def _parse_json(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise
        return json.loads(m.group(0))


def _clean_time(t):
    if not t or not isinstance(t, str):
        return None
    m = re.fullmatch(r"\s*(\d{1,2}):(\d{2})(?::\d{2})?\s*", t)
    return f"{int(m.group(1)):02d}:{m.group(2)}" if m else None


def _clean_date(d):
    return d.strip() if isinstance(d, str) and re.fullmatch(r"\s*\d{4}-\d{2}-\d{2}\s*", d) else None


def parse_prediction(text):
    j = _parse_json(text)
    return dict(title=(j.get("title") or "").strip(), date=_clean_date(j.get("date")), start_time=_clean_time(j.get("start_time")),
                end_time=_clean_time(j.get("end_time")), location=(j.get("location") or "").strip(),
                description=(j.get("description") or "").strip(), contact=(j.get("contact") or "").strip(),
                recurring=bool(j.get("recurring")), raw_date=j.get("raw_date") or "", raw_time=j.get("raw_time") or "")


# ----------------------------------------------------------------------------------------------- running one LLM
_log_lock = threading.Lock()


def log(msg):
    with _log_lock:
        print(msg, flush=True)


def slug(label):
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def run_model(m, items, ref, key, base, folder):
    """calls the model on every flyer, scores it like test_model.py (minus SKIP_FIELDS), writes <folder>/per_example.csv"""
    session = requests.Session()
    state = {"temperature": 0}
    prompt = PROMPT.format(ref=ref.isoformat())
    recs = []
    for i, gt in enumerate(items, 1):
        text, usage, pred, err = None, {}, None, None
        t0 = time.perf_counter()
        try:
            text, usage = query(session, base, key, m["id"], prompt, gt["image"], state)
            pred = parse_prediction(text)
        except Exception as e:
            err = repr(e)[:200]
        seconds = time.perf_counter() - t0
        scores = {f: s for f, (_, s) in T.score_example(gt, pred).items() if f not in SKIP_FIELDS}
        overall = sum(scores.values()) / len(scores) if scores else float("nan")
        in_t, out_t = usage.get("prompt_tokens"), usage.get("completion_tokens")
        recs.append(dict(name=gt["name"], seconds=None if err else seconds, error=err, pred=pred or {}, scores=scores, in_tokens=in_t, out_tokens=out_t))
        cost = f"  ${(in_t * m['in_price'] + out_t * m['out_price']) / 1e6:.4f}" if in_t is not None and out_t is not None else "  (no token usage returned)"
        wrong = [f for f, s in scores.items() if s < 0.9995]
        log(f"[{m['label']}] [{i:>3}/{len(items)}] {gt['name']:<30} " + (f"ERROR {err}" if err else f"{seconds:5.2f} s  acc {100 * overall:5.1f}%{cost}")
            + (f"  wrong: {', '.join(wrong)}" if wrong and not err else ""))
    save_run(folder, m, recs)


def save_run(folder, m, recs):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "meta.json").write_text(json.dumps(dict(label=m["label"], id=m["id"], in_price=m["in_price"], out_price=m["out_price"]), indent=2), encoding="utf-8")
    with open(folder / "per_example.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["image", "seconds", "overall_accuracy", "perfect"] + [f"{x}_score" for x in T.FIELDS] + ["pred_" + x for x in T.FIELDS]
                   + ["raw_date_read", "raw_time_read", "error", "in_tokens", "out_tokens"])
        for r in recs:
            sc = r["scores"]
            overall = sum(sc.values()) / len(sc) if sc else float("nan")
            p = r["pred"]
            w.writerow([r["name"], r["seconds"], round(overall, 4), bool(sc) and all(s >= 0.9995 for s in sc.values())]
                       + [round(sc[x], 3) if x in sc else "" for x in T.FIELDS] + [p.get(x, "") for x in T.FIELDS]
                       + [p.get("raw_date", ""), p.get("raw_time", ""), r["error"] or "", r["in_tokens"] if r["in_tokens"] is not None else "",
                          r["out_tokens"] if r["out_tokens"] is not None else ""])


# ----------------------------------------------------------------------------------------------- loading + summarizing (works for LLM runs AND test_model.py's output)
def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def load_rows(folder, in_price=0.0, out_price=0.0, free=False):
    """reads <folder>/per_example.csv; scores/overall/perfect are recomputed without SKIP_FIELDS, cost from tokens x current prices"""
    rows = []
    with open(Path(folder) / "per_example.csv", newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            scores = {}
            for x in SCORED_FIELDS:
                v = _num(r.get(f"{x}_score"))
                if v is not None:
                    scores[x] = v
            seconds = _num(r.get("seconds"))
            in_t, out_t = _num(r.get("in_tokens")), _num(r.get("out_tokens"))
            cost = 0.0 if free else ((in_t * in_price + out_t * out_price) / 1e6 if in_t is not None and out_t is not None else None)
            rows.append(dict(name=r["image"], seconds=seconds, crashed=seconds is None, scores=scores,
                             overall=sum(scores.values()) / len(scores) if scores else float("nan"),
                             perfect=bool(scores) and all(s >= 0.9995 for s in scores.values()),
                             in_tokens=in_t, out_tokens=out_t, cost=cost))
    return rows


def summarize_rows(rows):
    n = len(rows)
    fields = {}
    for f in SCORED_FIELDS:
        v = [r["scores"][f] for r in rows if f in r["scores"]]
        if v:
            fields[f] = dict(n=len(v), exact=100 * sum(s >= 0.9995 for s in v) / len(v), score=100 * statistics.mean(v))
    times = [r["seconds"] for r in rows if r["seconds"] is not None]
    overall = [r["overall"] for r in rows if r["overall"] == r["overall"]]
    costs = [r["cost"] for r in rows if r["cost"] is not None]
    return dict(n=n, crashed=sum(r["crashed"] for r in rows),
                accuracy=100 * statistics.mean(overall) if overall else float("nan"),
                perfect=100 * sum(r["perfect"] for r in rows) / n if n else float("nan"),
                fields=fields,
                sec_mean=statistics.mean(times) if times else float("nan"), sec_median=statistics.median(times) if times else float("nan"),
                in_tokens=int(sum(r["in_tokens"] or 0 for r in rows)), out_tokens=int(sum(r["out_tokens"] or 0 for r in rows)),
                cost_total=sum(costs), cost_missing=n - len(costs),
                cost_per_1000=1000 * statistics.mean(costs) if costs else None)


def print_table(runs):
    print("\n" + "=" * 118)
    print(f"RESULTS  ({runs[0]['summary']['n']} flyers each; scored on: {', '.join(SCORED_FIELDS)})")
    print("=" * 118)
    print(f"{'model':<24}{'accuracy %':>11}{'perfect %':>11}{'mean s':>9}{'median s':>10}{'in tokens':>12}{'out tokens':>12}{'total $':>10}{'$/1000 flyers':>15}{'crashed':>9}")
    print("-" * 118)
    for r in sorted(runs, key=lambda r: -r["summary"]["accuracy"]):
        s = r["summary"]
        cost = "-" if r["family"] == "Ours" else ("n/a" if s["cost_per_1000"] is None else f"{s['cost_total']:.4f}")
        per = "$0 (local)" if r["family"] == "Ours" else ("n/a" if s["cost_per_1000"] is None else f"{s['cost_per_1000']:.2f}")
        toks = ("-", "-") if r["family"] == "Ours" else (f"{s['in_tokens']:,}", f"{s['out_tokens']:,}")
        print(f"{r['label']:<24}{s['accuracy']:>11.1f}{s['perfect']:>11.1f}{s['sec_mean']:>9.2f}{s['sec_median']:>10.2f}{toks[0]:>12}{toks[1]:>12}{cost:>10}{per:>15}{s['crashed']:>9}")
        if s["cost_missing"] and r["family"] != "Ours":
            print(f"   ^ {s['cost_missing']} call(s) of {r['label']} returned no token usage, so the cost is incomplete")


def save_summary_csv(runs, path):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["model", "flyers", "crashed", "accuracy_pct", "perfect_pct", "mean_seconds", "median_seconds", "input_tokens", "output_tokens",
                    "total_cost_usd", "cost_per_1000_flyers_usd", "flyers_without_token_usage"] + [f"{x}_score_pct" for x in SCORED_FIELDS])
        for r in sorted(runs, key=lambda r: -r["summary"]["accuracy"]):
            s = r["summary"]
            w.writerow([r["label"], s["n"], s["crashed"], round(s["accuracy"], 2), round(s["perfect"], 2), round(s["sec_mean"], 3), round(s["sec_median"], 3),
                        s["in_tokens"], s["out_tokens"], round(s["cost_total"], 5), "" if s["cost_per_1000"] is None else round(s["cost_per_1000"], 3),
                        s["cost_missing"]] + [round(s["fields"][x]["score"], 2) if x in s["fields"] else "" for x in SCORED_FIELDS])
    print(f"Saved {path}")


# ----------------------------------------------------------------------------------------------- charts
def _color(r):
    return FAMILY_COLORS.get(r["family"], "#888888")


def _legend(fig, runs, plt):
    from matplotlib.patches import Patch
    fams = []
    for r in runs:
        if r["family"] not in fams:
            fams.append(r["family"])
    fig.legend(handles=[Patch(color=FAMILY_COLORS.get(f, "#888"), label="Calendar Helper" if f == "Ours" else f) for f in fams],
               loc="lower center", ncol=len(fams), fontsize=10, frameon=False)


def _save_fig(fig, path):
    """savefig, but if Windows refuses to write that file (often because it is open in a viewer/preview or being synced by
    OneDrive) save under a new name instead of crashing; returns the path actually written"""
    try:
        fig.savefig(path, dpi=130)
        return path
    except OSError as e:
        path = Path(path)
        alt = path.with_name(f"{path.stem}_{time.strftime('%H%M%S')}{path.suffix}")
        print(f"Could not write {path} ({e}); saving as {alt} instead. Close the old file if it is open in another program.")
        fig.savefig(alt, dpi=130)
        return alt


def plot_overview(runs, path):
    plt = T._pyplot()
    if plt is None:
        return
    runs = sorted(runs, key=lambda r: -r["summary"]["accuracy"])
    labels = [r["label"] for r in runs]
    ys = list(range(len(runs)))
    colors = [_color(r) for r in runs]
    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5))

    ax = axes[0, 0]                                                             # overall accuracy
    ax.barh(ys, [r["summary"]["accuracy"] for r in runs], color=colors)
    for y, r in zip(ys, runs):
        s = r["summary"]
        ax.text(s["accuracy"] + 1, y, f"{s['accuracy']:.1f}%   (every field exact: {s['perfect']:.0f}%)", va="center", fontsize=8)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 150)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("average accuracy per flyer (%)")
    ax.set_title("Overall accuracy")

    ax = axes[0, 1]                                                             # field heatmap
    fields = [f for f in SCORED_FIELDS if any(f in r["summary"]["fields"] for r in runs)]
    mat = [[r["summary"]["fields"].get(f, {}).get("score", float("nan")) for f in fields] for r in runs]
    ax.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=0, vmax=100)
    for i, row in enumerate(mat):
        for j, v in enumerate(row):
            if v == v:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=9)
    ax.set_xticks(range(len(fields)))
    ax.set_xticklabels(fields, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.set_title("Score per field (%)  (text fields = similarity)")

    ax = axes[1, 0]                                                             # processing time, every flyer a dot
    rng = random.Random(0)
    allt = []
    for y, r in zip(ys, runs):
        t = [x["seconds"] for x in r["rows"] if x["seconds"] is not None]
        allt += t
        ax.scatter(t, [y + rng.uniform(-0.28, 0.28) for _ in t], s=10, alpha=0.35, color=_color(r))
        if t:
            ax.scatter([statistics.mean(t)], [y], marker="D", s=55, color="white", edgecolor="k", zorder=3)
    if allt and max(allt) / max(min(allt), 1e-6) > 20:
        ax.set_xscale("log")
    T._plain_axis(ax, "x")                                                      # 0.1, 1, 10 instead of 10^-1, 10^0, 10^1
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{r['label']}\nmean {r['summary']['sec_mean']:.2f} s" for r in runs], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("seconds per flyer  (each dot = one flyer, diamond = mean)")
    ax.set_title("Processing time")

    ax = axes[1, 1]                                                             # cost
    vals = [r["summary"]["cost_per_1000"] for r in runs]
    top = max([v for v in vals if v] or [1])
    ax.barh(ys, [v or 0 for v in vals], color=colors)
    for y, r, v in zip(ys, runs, vals):
        txt = "$0 (runs locally)" if r["family"] == "Ours" else ("n/a (no token usage returned)" if v is None else f"${v:,.2f}")
        ax.text((v or 0) + top * 0.01, y, txt, va="center", fontsize=8)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlim(0, top * 1.4)
    ax.set_xlabel("US dollars per 1,000 flyers")
    ax.set_title("Cost (from the tokens each call used)")

    n = runs[0]["summary"]["n"]
    fig.suptitle(f"Flyer reader: Calendar Helper vs LLMs on {n} labelled flyers  (scored on {', '.join(SCORED_FIELDS)})", fontsize=13)
    _legend(fig, runs, plt)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    path = _save_fig(fig, path)
    plt.close(fig)
    print(f"Saved chart {path}")


def _dollar_axis(ax, axis="x", min_tick=0.0):
    """label a money axis with real dollar amounts ($0, $1, $5, $20 ...) instead of 10^x; on a symlog axis it picks tidy 1-2-5 ticks"""
    import math
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

    def money(v, _pos=None):
        return f"${v:,.0f}" if abs(v - round(v)) < 1e-9 else f"${v:,.2f}"
    target = ax.xaxis if axis == "x" else ax.yaxis
    if target.get_scale() == "symlog":
        hi = (ax.get_xlim() if axis == "x" else ax.get_ylim())[1]
        ticks = [0.0] + [round(m * 10.0 ** k, 6) for k in range(-3, math.ceil(math.log10(hi)) + 1) for m in (1, 2, 5)
                         if min_tick <= round(m * 10.0 ** k, 6) <= hi]
        target.set_major_locator(FixedLocator(ticks))
        target.set_minor_formatter(NullFormatter())
    target.set_major_formatter(FuncFormatter(money))


def plot_tradeoffs(runs, path):
    plt = T._pyplot()
    if plt is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    acc = [r["summary"]["accuracy"] for r in runs]
    lo = max(0, min(acc) - 8)

    ax = axes[0]                                                                # accuracy vs cost
    pts = [(r, r["summary"]["cost_per_1000"]) for r in runs if r["summary"]["cost_per_1000"] is not None]
    for r, c in pts:
        ax.scatter(c, r["summary"]["accuracy"], s=110, color=_color(r), edgecolor="k", zorder=3, clip_on=False)
        ax.annotate(r["label"], (c, r["summary"]["accuracy"]), xytext=(7, 5), textcoords="offset points", fontsize=9)
    positive = [c for _, c in pts if c > 0]
    if positive:
        ax.set_xscale("symlog", linthresh=min(positive) / 2)
        ax.set_xlim(left=0, right=max(positive) * 2.5)
    _dollar_axis(ax, "x", min_tick=min(positive) / 2 if positive else 0)
    ax.set_ylim(lo, 102)
    ax.set_xlabel("US dollars per 1,000 flyers  (log scale; Calendar Helper = $0)")
    ax.set_ylabel("average accuracy per flyer (%)")
    ax.set_title("Accuracy vs cost  (top-left is best)")
    ax.grid(alpha=0.3)

    ax = axes[1]                                                                # accuracy vs time
    for r in runs:
        s = r["summary"]
        ax.scatter(s["sec_mean"], s["accuracy"], s=110, color=_color(r), edgecolor="k", zorder=3)
        ax.annotate(r["label"], (s["sec_mean"], s["accuracy"]), xytext=(7, 5), textcoords="offset points", fontsize=9)
    times = [r["summary"]["sec_mean"] for r in runs]
    if max(times) / max(min(times), 1e-6) > 20:
        ax.set_xscale("log")
    T._plain_axis(ax, "x")
    ax.set_ylim(lo, 102)
    ax.set_xlabel("mean seconds per flyer")
    ax.set_ylabel("average accuracy per flyer (%)")
    ax.set_title("Accuracy vs speed  (top-left is best)")
    ax.grid(alpha=0.3)

    _legend(fig, runs, plt)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    path = _save_fig(fig, path)
    plt.close(fig)
    print(f"Saved chart {path}")


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", help="folder with the test flyers")
    ap.add_argument("--labels", help="the hand-labelled CSV (same one used for test_model.py)")
    ap.add_argument("--ref-date", default=date.today().isoformat(), help="what 'today' is for flyers with no year (YYYY-MM-DD)")
    ap.add_argument("--out", default="benchmark_results")
    ap.add_argument("--our-model-dir", default="test_results", help="the --out folder of your test_model.py run for our model")
    ap.add_argument("--only", help="comma-separated words; run only models whose name contains one of them")
    ap.add_argument("--limit", type=int, help="only use the first N flyers (cheap smoke test)")
    ap.add_argument("--workers", type=int, default=1, help="how many models to run at the same time")
    ap.add_argument("--reuse", action="store_true", help="skip models that already have complete results in --out")
    ap.add_argument("--list-models", action="store_true", help="print the model ids your key can use and stop")
    args = ap.parse_args()

    if args.list_models:
        key, base = api_cfg()
        for a in available_models(key, base) or []:
            print(a)
        return
    if not args.images or not args.labels:
        sys.exit("Give --images my_test_flyers and --labels labels.csv  (or --list-models).")
    ref = date.fromisoformat(args.ref_date)
    items = T.read_labels(args.labels, args.images)
    if args.limit:
        items = items[:args.limit]
    models = MODELS
    if args.only:
        words = [w.strip().lower() for w in args.only.split(",") if w.strip()]
        models = [m for m in MODELS if any(w in m["label"].lower() or w in m["id"].lower() for w in words)]
        if not models:
            sys.exit(f"--only {args.only!r} matches none of the models in MODELS.")
    out = Path(args.out)
    names = {it["name"] for it in items}

    def done(m):
        p = out / slug(m["label"]) / "per_example.csv"
        if not (args.reuse and p.exists()):
            return False
        with open(p, newline="", encoding="utf-8-sig") as f:
            return {r["image"] for r in csv.DictReader(f)} == names

    todo = [m for m in models if not done(m)]
    if todo:
        key, base = api_cfg()
        print(f"{len(items)} flyers, reference date {ref}; checking {len(todo)} model id(s) ...")
        todo = resolve_ids(todo, available_models(key, base))
        print(f"running {len(todo)} model(s) on {len(items)} flyers each ({args.workers} at a time) ...\n")
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futures = [(m, ex.submit(run_model, m, items, ref, key, base, out / slug(m["label"]))) for m in todo]
            for m, fu in futures:
                try:
                    fu.result()
                except Exception as e:
                    print(f"  {m['label']} stopped: {e!r}")

    runs = []
    for m in models:
        folder = out / slug(m["label"])
        if (folder / "per_example.csv").exists():
            runs.append(dict(label=m["label"], family=m["family"], rows=load_rows(folder, m["in_price"], m["out_price"])))
    ours = Path(args.our_model_dir)
    if (ours / "per_example.csv").exists():
        runs.append(dict(label=OUR_LABEL, family="Ours", rows=load_rows(ours, free=True)))
    else:
        print(f"\n(no results for our model in {ours}/ : run test_model.py with --out {ours} first; charts will show the LLMs only)")
    if not runs:
        sys.exit("No results to report.")

    common = set.intersection(*[{r["name"] for r in run["rows"]} for run in runs])           # compare every model on the same flyers
    for run in runs:
        if len(common) != len(run["rows"]):
            print(f"note: {run['label']}: using {len(common)} of its {len(run['rows'])} flyers (the ones every model has)")
        run["rows"] = [r for r in run["rows"] if r["name"] in common]
        run["summary"] = summarize_rows(run["rows"])
    print_table(runs)
    save_summary_csv(runs, out / "benchmark_summary.csv")
    plot_overview(runs, out / "benchmark_overview.png")
    plot_tradeoffs(runs, out / "benchmark_tradeoffs.png")


if __name__ == "__main__":
    main()
