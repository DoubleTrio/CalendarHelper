#!/usr/bin/env python3
"""Turn a folder of scraped flyer images into a training set in the same format as your generated flyer_dataset
(an images/ folder + annotations.jsonl), using an OCR engine for the text-line boxes and an LLM for the labels.

WHY TWO TOOLS: your three models train on PIXEL-ACCURATE text-line boxes (quads). Language models cannot give boxes that
precise, so the OCR engine (EasyOCR) finds the lines and their boxes, and the LLM (protected.gpt-5.6-luna) looks at the flyer
plus the numbered OCR lines and (a) tags each line title / day / time / location / contact / description / other, fixing OCR
misreads, and (b) reads the date, time and recurrence information (multi-day events, "Every Friday", ...).

SETUP (PowerShell):
    python -m pip install easyocr requests opencv-python numpy        (EasyOCR downloads its models on first use)
    $env:TAMUS_AI_CHAT_API_KEY = "YOUR_API_KEY_HERE"
    $env:TAMUS_AI_CHAT_API_ENDPOINT = "https://chat-api.tamu.ai"

RUN:
    0) (free, no API calls) check that the OCR finds the text on your flyers; look at flyer_real/preview_ocr/
        python make_annotations.py --images scraped_flyers --out flyer_real --ocr-only --preview 20
       Missing text?  try  --ocr rapid  (needs: python -m pip install rapidocr-onnxruntime)  or lower  --ocr-text-thr 0.4 --ocr-low-text 0.25
    1) smoke test on 5 flyers, then open flyer_real/preview/ and check that the coloured boxes and tags look right
        python make_annotations.py --images scraped_flyers --out flyer_real --ref-date 2026-11-17 --limit 5 --preview 5
    2) everything (safe to stop and re-run: finished flyers are cached in flyer_real/_cache and are not paid for twice)
        python make_annotations.py --images scraped_flyers --out flyer_real --ref-date 2026-11-17 --workers 4 --preview 30

OUTPUT in --out:
    images/web_<id>.jpg          the flyers (EXIF rotation applied, longest side <= --max-side), ASCII file names
    annotations.jsonl            the flyers that passed the automatic checks
    annotations_review.jsonl     flyers that failed a check (see review.csv for why); excluded unless --keep-flagged
    review.csv                   one row per flyer with its problems and notes
    preview/                     pictures with the boxes and tags drawn on, for spot checks
    preview_ocr/                 (--ocr-only) the raw OCR boxes, before any tagging
    _cache/                      raw OCR + LLM answers (re-building annotations.jsonl from them costs nothing).
                                 A flyer is re-done (and paid for again) if you change the OCR settings or the prompt.

USE IT FOR TRAINING: in Flyer_Classification.py set
    DATA_PATH = ['./flyer_dataset', './flyer_real']        (the loader takes a list of folders)
"""
import argparse
import base64
import csv
import difflib
import hashlib
import json
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from pathlib import Path

import cv2
import numpy as np
import requests

# ----------------------------------------------------------------------------------------------- settings
MODEL = "protected.gpt-5.6-luna"
PRICE_IN, PRICE_OUT = 0.20, 1.20                 # $ per 1M tokens (input, output) for the cost estimate
OCR_LANGS = ["en"]
OCR_DEFAULTS = dict(text_thr=0.5, low_text=0.3, mag=1.5)     # EasyOCR's own defaults are 0.7 / 0.4 / 1.0: these find more (stylized, small) text
MAX_BOXES = 150                                  # keep the 150 most confident OCR boxes of a flyer
TAGS = ["title", "description", "location", "day", "time", "contact", "other"]      # same names as TAGS in Flyer_DataLoader.py
CORE_TAGS = ("title", "day", "time", "location")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
TAG_COLORS = {"title": (0, 0, 255), "day": (0, 160, 0), "time": (200, 120, 0), "location": (200, 0, 200),
              "contact": (0, 140, 255), "description": (160, 160, 0), "other": (130, 130, 130)}       # BGR, for the preview pictures

PROMPT = """You are building training data for a system that reads event flyers.
You get ONE flyer image and a numbered list of text boxes that an OCR engine found on it (id, the text it read, and where the box is:
x/y of its centre and its height, as % of the image). The OCR text can contain mistakes.

TASK A - for EVERY OCR box (every id from 0 to {N_LAST}, once each, in order) give its tag and its text.
Text = exactly as PRINTED on the flyer (keep capitalisation, punctuation, symbols). Only correct OCR mistakes you can clearly see in the image.
Never add words that are not in that box, never reword, never merge boxes.
Tags:
  title        the event's name / headline: every line of it, including a subtitle or tagline that belongs to the name.
  day          anything that says WHEN by date: weekday, date, month, year, date ranges, and repetition phrases such as
               "Every Friday", "Saturdays", "First Thursday of every month", "Weekly". A weekday that is just part of the event's
               NAME or brand ("Pluto Saturdays", "Taco Tuesday") belongs to the title, not to day.
  time         start / end / doors times ("7 PM", "6:30-8:30 PM", "Doors 6 | Show 7", "Noon").
  location     where it happens: venue, room, street address, city / state / zip; for online events the platform and join link (Zoom, YouTube Live...).
               City names that are only part of the artwork (signs, tour or route lists, "Detroit -> Houston") are other, unless that is where the event is.
  contact      phone numbers, e-mail addresses, websites, social handles, RSVP / ticket / registration links, "contact Jane Doe".
  description  other text about the event itself: what happens, who or what is featured, performers / speakers, agenda, price / admission,
               age limits, food, dress code, "all welcome".
  other        decoration and anything not about the event: bullets, dividers, logos, sponsor or organiser brand names, watermarks, photo credits,
               stray symbols or fragments from artwork, text you cannot read.
If ONE box mixes two kinds of text (e.g. "SAT OCT 10 | 7 PM"), split it into parts in reading order, each with its own tag and text.
Almost every box is a single part.

TASK B - read the flyer as a whole and fill "event". Use null / false / [] when the flyer does not say.
DATE
  first_date     YYYY-MM-DD of the first day. A printed year always wins. If no year is printed, use the reference date {REF}: take the earliest date
                 on or after it; if a weekday is printed with the date, take the first such year in which that date really falls on that weekday.
                 Add "year not printed" to "uncertain" when you had to choose.
  printed_weekday  the weekday exactly as printed next to the date ("Sat", "Tuesday"), or null. Do NOT compute it.
  kind           "single" one date | "range" ONE event over consecutive days ("Oct 10-12", "Fri-Sun, June 6-8", "Dec 30 - Jan 2")
                 | "multiple" separate dates ("Oct 3, 10 and 17") | "recurring" it repeats | "none" no date printed.
  end_date       range only: the LAST day (carry month / year across the boundary).
  extra_dates    multiple only: the other printed dates (never invent any).
  recurring      true only if the flyer SAYS the event repeats ("Every Friday", "Fridays", "weekly", "every other Tuesday", "first Thursday of every month", "daily", "Mon-Fri").
                 A series name alone ("Pluto Saturdays") does not count: if a specific date is also printed ("Saturday March 7th") it is ONE dated event (kind "single").
  frequency      "daily" | "weekly" | "biweekly" | "monthly" | "yearly" | "other" (recurring only).  "Mon-Fri" = weekly with weekdays Monday..Friday.
  weekdays       full English names of the weekdays it repeats on, if stated.   ordinals: "first" | "second" | "third" | "fourth" | "last" if stated.
  until          the last date of the series if printed, else null.
  For a recurring event first_date stays null unless the flyer prints a start date ("starting Oct 3"). NEVER make a date up from a weekday alone.
TIME (24-hour HH:MM)
  start_24h      when the event STARTS (the show / start time), NOT the doors time. If only a doors time is printed, start_24h is null.
  end_24h        only if an end time is printed ("until late" -> null). Do not guess.      doors_24h: the doors / check-in time if printed.
  "7-9 PM" -> 19:00 and 21:00 (the PM applies to both). Noon = 12:00, midnight = 00:00.
  Several start times ("2 PM & 7 PM"): earliest in start_24h, the rest in extra_starts.      "All day": all_day true, times null.
  If AM/PM is not printed choose the most plausible and add "am/pm assumed" to "uncertain".
virtual          true only if the event is online-only.
is_event_flyer   false if the image is not an announcement of an event.
missed_text      text that is clearly readable on the flyer but not inside ANY OCR box: [{"tag": ..., "text": ...}], else [].

Return ONLY this JSON object (no markdown, no commentary):
{
  "is_event_flyer": true,
  "lines": [ {"id": 0, "parts": [ {"tag": "title", "text": "..."} ]}, ... ],
  "missed_text": [],
  "event": {
    "date": {"first_date": null, "end_date": null, "printed_weekday": null, "kind": "none", "extra_dates": [],
             "recurring": false, "frequency": null, "weekdays": [], "ordinals": [], "until": null},
    "time": {"start_24h": null, "end_24h": null, "doors_24h": null, "extra_starts": [], "all_day": false},
    "virtual": false
  },
  "uncertain": []
}

OCR boxes:
{OCR_LINES}"""


# ----------------------------------------------------------------------------------------------- geometry (exact copies of the helpers in Flyer_DataLoader.py)
def _rect(c, u, v, w, h):
    # rectangle with centre c, text direction u (unit), perpendicular v, width w, height h -> (tl, tr, br, bl)
    return np.array([c - u * w / 2 - v * h / 2, c + u * w / 2 - v * h / 2, c + u * w / 2 + v * h / 2, c - u * w / 2 + v * h / 2], np.float32)


def canonical_from_box(box):
    # a rotated rectangle (4 points, any order) -> quad in reading direction
    box = np.asarray(box, np.float32)
    c = box.mean(0)
    e1, e2 = box[1] - box[0], box[2] - box[1]
    l1, l2 = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
    if max(l1, l2) / max(min(l1, l2), 1e-6) >= 1.25:          # clearly longer one way: that is the text direction
        u_vec, h = (e1, l2) if l1 >= l2 else (e2, l1)
    else:                                                      # roughly square (a single letter): assume upright
        u_vec, h = (e1, l2) if abs(e1[0]) >= abs(e2[0]) else (e2, l1)
    w = float(np.linalg.norm(u_vec))
    u = u_vec / max(w, 1e-6)
    if u[0] < 0:
        u = -u
    v = np.array([-u[1], u[0]], np.float32)
    return _rect(c, u, v, w, h)


def slice_quad(q, f0, f1):
    """the piece of a quad between fractions f0 and f1 of its length"""
    q = np.asarray(q, float)
    top = lambda t: q[0] + (q[1] - q[0]) * t
    bot = lambda t: q[3] + (q[2] - q[3]) * t
    return np.array([top(f0), top(f1), bot(f1), bot(f0)])


def bbox_of(quads):
    pts = np.concatenate([np.asarray(q, float).reshape(-1, 2) for q in quads])
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    return [int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))]


def reading_order(lines):
    """top to bottom, left to right inside a row"""
    rows = []
    for l in sorted(lines, key=lambda l: (l["bbox"][1] + l["bbox"][3]) / 2):
        cy, h = (l["bbox"][1] + l["bbox"][3]) / 2, l["bbox"][3] - l["bbox"][1]
        if rows and abs(cy - rows[-1]["cy"]) < 0.5 * max(h, rows[-1]["h"]):
            rows[-1]["items"].append(l)
        else:
            rows.append(dict(cy=cy, h=h, items=[l]))
    return [l for r in rows for l in sorted(r["items"], key=lambda l: l["bbox"][0])]


def merge_lines(lines, gap_ratio):
    """one visual row of the same kind of text = ONE line (like your generated data): join neighbouring boxes with the same tag,
    on the same row, whose gap is at most gap_ratio x the letter height ("ALL" "BLACK" "ATTIRE" -> "ALL BLACK ATTIRE")"""
    if gap_ratio <= 0:
        return lines

    def flat(l):
        q = np.asarray(l["quad"], float)
        d = q[1] - q[0]
        return abs(d[1]) <= 0.1 * max(abs(d[0]), 1e-6)

    out, cur = [], None
    for l in reading_order(lines):
        if cur is not None and cur["label"] == l["label"] and flat(cur) and flat(l):
            ha, hb = cur["bbox"][3] - cur["bbox"][1], l["bbox"][3] - l["bbox"][1]
            same_row = abs((cur["bbox"][1] + cur["bbox"][3]) / 2 - (l["bbox"][1] + l["bbox"][3]) / 2) < 0.35 * max(ha, hb)
            gap = l["bbox"][0] - cur["bbox"][2]
            if same_row and 0.7 <= ha / max(hb, 1) <= 1.4 and -0.3 * max(ha, hb) <= gap <= gap_ratio * max(ha, hb):
                pts = np.concatenate([np.asarray(cur["quad"], np.float32), np.asarray(l["quad"], np.float32)])
                q = canonical_from_box(cv2.boxPoints(cv2.minAreaRect(pts)))
                cur.update(text=cur["text"] + " " + l["text"], quad=np.round(q, 1).tolist(), bbox=bbox_of([q]),
                           ocr_text=cur["ocr_text"] + " " + l["ocr_text"], ocr_conf=min(cur["ocr_conf"], l["ocr_conf"]),
                           split_estimated=cur["split_estimated"] or l["split_estimated"])
                continue
        out.append(l)
        cur = l
    return out


# ----------------------------------------------------------------------------------------------- images + OCR
def read_image(path):
    data = np.fromfile(str(path), np.uint8)             # imdecode(fromfile) also works with non-ASCII Windows paths
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def prepare_images(src_dir, out_dir, max_side):
    """copies every readable, non-duplicate flyer to out/images/web_<hash>.jpg -> list of dicts"""
    img_dir = Path(out_dir) / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    items, seen, skipped = [], set(), []
    for p in sorted(q for q in Path(src_dir).rglob("*") if q.suffix.lower() in IMAGE_EXTS):
        raw = np.fromfile(str(p), np.uint8)
        key = hashlib.sha1(raw.tobytes()).hexdigest()[:10]
        if key in seen:
            skipped.append(f"{p.name}: duplicate")
            continue
        seen.add(key)
        name, dst = f"web_{key}.jpg", img_dir / f"web_{key}.jpg"
        img = read_image(dst) if dst.exists() else cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if img is None:
            skipped.append(f"{p.name}: cannot be read")
            continue
        if not dst.exists():
            h, w = img.shape[:2]
            s = max_side / max(h, w)
            if s < 1:
                img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(dst))
        items.append(dict(name=name, path=str(dst), w=img.shape[1], h=img.shape[0], source=p.name))
    for s in skipped:
        print("  skipped", s)
    return items


def make_ocr(engine="easyocr", gpu=None, text_thr=None, low_text=None, mag=None):
    """-> function(image_path) -> [{"box": 4 corner points, "text": str, "conf": float}]   (add another engine here if you like)"""
    p = dict(OCR_DEFAULTS)
    p.update({k: v for k, v in dict(text_thr=text_thr, low_text=low_text, mag=mag).items() if v is not None})
    if engine == "rapid":
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError:
            sys.exit("RapidOCR is not installed:  python -m pip install rapidocr-onnxruntime")
        eng = RapidOCR()

        def run_rapid(path):
            result, _ = eng(str(path))
            out = []
            for box, text, conf in (result or []):
                text = (text or "").strip()
                if text:
                    out.append(dict(box=[[float(x), float(y)] for x, y in box], text=text, conf=float(conf)))
            return out
        return run_rapid
    try:
        import easyocr
    except ImportError:
        sys.exit("EasyOCR is not installed:  python -m pip install easyocr")
    if gpu is None:
        try:
            import torch
            gpu = torch.cuda.is_available()
        except Exception:
            gpu = False
    reader = easyocr.Reader(OCR_LANGS, gpu=gpu)

    def run(path):
        out = []
        for box, text, conf in reader.readtext(str(path), text_threshold=p["text_thr"], low_text=p["low_text"], mag_ratio=p["mag"], min_size=10):
            text = (text or "").strip()
            if text:
                out.append(dict(box=[[float(x), float(y)] for x, y in box], text=text, conf=float(conf)))
        return out
    return run


def ocr_signature(engine, text_thr, low_text, mag, min_conf):
    """cached answers are only reused if the OCR settings and the prompt are unchanged"""
    p = dict(OCR_DEFAULTS)
    p.update({k: v for k, v in dict(text_thr=text_thr, low_text=low_text, mag=mag).items() if v is not None})
    return f"{engine}|{p['text_thr']}|{p['low_text']}|{p['mag']}|{min_conf}|{hashlib.sha1(PROMPT.encode()).hexdigest()[:8]}"


# ----------------------------------------------------------------------------------------------- the LLM call
_state = dict(temperature=0)


def api_cfg():
    import os
    key = os.environ.get("TAMUS_AI_CHAT_API_KEY")
    if not key:
        sys.exit('Set TAMUS_AI_CHAT_API_KEY first ($env:TAMUS_AI_CHAT_API_KEY = "..." in PowerShell).')
    return key, os.environ.get("TAMUS_AI_CHAT_API_ENDPOINT", "https://chat-api.tamu.ai").rstrip("/")


def _extract_json(text):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise
        return json.loads(m.group(0))


def ask_llm(base, key, model, prompt, image_path):
    """-> (parsed JSON, usage). Retries rate limits and unparsable answers; drops 'temperature' for models that refuse it."""
    mime = "image/jpeg"
    url = f"data:{mime};base64," + base64.b64encode(Path(image_path).read_bytes()).decode()
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    attempt = 0
    while True:
        body = {"model": model, "stream": False,
                "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": url}}]}]}
        if _state["temperature"] is not None:
            body["temperature"] = _state["temperature"]
        r = requests.post(f"{base}/api/chat/completions", headers=headers, json=body, timeout=400)
        if r.status_code == 400 and "temperature" in body and "temperature" in r.text.lower():
            _state["temperature"] = None
            continue
        if r.status_code in (429, 500, 502, 503, 504) and attempt < 4:
            attempt += 1
            time.sleep(2 ** attempt)
            continue
        if not r.ok:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
        j = r.json()
        content = j["choices"][0]["message"]["content"]
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        usage = j.get("usage") or {}
        try:
            return _extract_json(content or ""), usage
        except json.JSONDecodeError:
            attempt += 1
            if attempt > 2:
                raise RuntimeError("the model did not return valid JSON: " + (content or "")[:200])


def ocr_list(boxes, W, H):
    rows = []
    for i, b in enumerate(boxes):
        pts = np.array(b["box"])
        x0, y0 = pts.min(0)
        x1, y1 = pts.max(0)
        rows.append(f"[{i}] {json.dumps(b['text'], ensure_ascii=False)}   (centre x={100 * (x0 + x1) / 2 / W:.0f}%, y={100 * (y0 + y1) / 2 / H:.0f}%, "
                    f"height={100 * (y1 - y0) / H:.1f}%)")
    return "\n".join(rows)


def cache_ok(path, sig):
    if not path.exists():
        return False
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("sig") == sig
    except Exception:
        return False


def process_one(item, ctx):
    """OCR + LLM for one flyer, cached in _cache/<name>.json. Returns the cache dict (or None if it failed)"""
    cache = ctx["cache_dir"] / (item["name"] + ".json")
    if cache_ok(cache, ctx["sig"]):
        return json.loads(cache.read_text(encoding="utf-8"))
    with ctx["ocr_lock"]:
        boxes = ctx["ocr"](item["path"])
    boxes = [b for b in boxes if b["conf"] >= ctx["min_conf"]]
    if len(boxes) > MAX_BOXES:
        keep = sorted(sorted(range(len(boxes)), key=lambda i: -boxes[i]["conf"])[:MAX_BOXES])
        boxes = [boxes[i] for i in keep]
    llm, usage = None, {}
    if boxes:
        prompt = PROMPT.replace("{N_LAST}", str(len(boxes) - 1)).replace("{REF}", ctx["ref"]).replace("{OCR_LINES}", ocr_list(boxes, item["w"], item["h"]))
        llm, usage = ask_llm(ctx["base"], ctx["key"], ctx["model"], prompt, item["path"])
    result = dict(sig=ctx["sig"], ocr=boxes, llm=llm, usage=dict(prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens")), model=ctx["model"])
    cache.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return result


# ----------------------------------------------------------------------------------------------- turning the answers into one annotation record
def valid_iso(s):
    if isinstance(s, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", s.strip()):
        try:
            return datetime.strptime(s.strip(), "%Y-%m-%d").date()
        except ValueError:
            return None
    return None


def valid_hhmm(s):
    m = re.fullmatch(r"\s*([01]?\d|2[0-3]):([0-5]\d)\s*", s) if isinstance(s, str) else None
    return f"{int(m.group(1)):02d}:{m.group(2)}" if m else None


def words_of(text, quad, label, group):
    out = []
    n = max(len(text), 1)
    for m in re.finditer(r"\S+", text):
        q = slice_quad(quad, m.start() / n, m.end() / n)
        out.append(dict(text=m.group(0), label=label, quad=np.round(q, 1).tolist(), bbox=bbox_of([q]), curved=False, line_group=group))
    return out


def build_event(llm, problems, notes):
    ev = llm.get("event") if isinstance(llm.get("event"), dict) else {}
    d, t = (ev.get("date") or {}), (ev.get("time") or {})
    day = {}
    first, end = valid_iso(d.get("first_date")), valid_iso(d.get("end_date"))
    kind = d.get("kind") if d.get("kind") in ("single", "range", "multiple", "recurring", "none") else "none"
    if d.get("first_date") and not first:
        problems.append(f"first_date {d.get('first_date')!r} is not a valid date")
    if first:
        day.update(iso=first.isoformat(), weekday=first.strftime("%A"), month=first.strftime("%B"), day=first.day, year=first.year)
        pw = d.get("printed_weekday")
        if isinstance(pw, str) and kind in ("single", "range", "multiple") and pw.strip()[:3].lower() != first.strftime("%a").lower():
            problems.append(f"flyer prints weekday {pw!r} but {first.isoformat()} is a {first.strftime('%A')}")
    if end and first and end > first:
        day["end_iso"] = end.isoformat()
    elif d.get("end_date"):
        problems.append(f"end_date {d.get('end_date')!r} is not after first_date")
    extra = [x.isoformat() for x in map(valid_iso, d.get("extra_dates") or []) if x]
    if extra:
        day["extra_dates"] = extra
    if d.get("recurring"):
        day["recurring"] = True
        wds = [w for w in (d.get("weekdays") or []) if isinstance(w, str)]
        if "weekday" not in day and wds:
            day["weekday"] = wds[0]
        for k in ("frequency", "ordinals"):
            if d.get(k):
                day[k] = d[k]
        if wds:
            day["weekdays"] = wds
        if valid_iso(d.get("until")):
            day["until"] = d["until"]
        kind = "recurring"
    day["kind"] = kind
    tm = {}
    for k in ("start_24h", "end_24h", "doors_24h"):
        if t.get(k) and not valid_hhmm(t.get(k)):
            problems.append(f"{k} {t.get(k)!r} is not HH:MM")
        if valid_hhmm(t.get(k)):
            tm[k] = valid_hhmm(t[k])
    xs = [valid_hhmm(x) for x in (t.get("extra_starts") or [])]
    if any(xs):
        tm["extra_starts"] = [x for x in xs if x]
    if t.get("all_day"):
        tm["all_day"] = True
    loc = {"kind": "virtual"} if ev.get("virtual") else {}
    notes.extend(str(x) for x in (llm.get("uncertain") or []))
    return day, tm, loc


def assemble(item, cached, ref, merge_gap=0.6):
    """-> (record or None, problems, notes)"""
    ocr, llm = cached.get("ocr") or [], cached.get("llm")
    problems, notes = [], []
    if not ocr:
        return None, ["the OCR found no text"], notes
    if not isinstance(llm, dict):
        return None, ["no usable answer from the model"], notes
    if llm.get("is_event_flyer") is False:
        problems.append("the model says this is not an event flyer")
    answers = {it["id"]: it for it in (llm.get("lines") or []) if isinstance(it, dict) and isinstance(it.get("id"), int)}
    W, H = item["w"], item["h"]
    lines, missing, changed = [], 0, 0
    for i, ob in enumerate(ocr):
        quad = canonical_from_box(ob["box"])
        quad[:, 0], quad[:, 1] = np.clip(quad[:, 0], 0, W), np.clip(quad[:, 1], 0, H)
        it, parts = answers.get(i), []
        for p in (it or {}).get("parts") or []:
            if isinstance(p, dict) and str(p.get("text") or "").strip():
                tag = p.get("tag") if p.get("tag") in TAGS else "other"
                parts.append((tag, str(p["text"]).strip()))
        if not parts:
            missing += 1
            parts = [("other", ob["text"])]
        joined = " ".join(t for _, t in parts)
        if difflib.SequenceMatcher(None, re.sub(r"\s+", "", ob["text"]).casefold(), re.sub(r"\s+", "", joined).casefold()).ratio() < 0.5:
            changed += 1
            notes.append(f"box {i}: OCR read {ob['text']!r}, model says {joined!r}")
        if len(parts) == 1:
            spans = [(0.0, 1.0)]
        else:                                                  # one OCR box holds several kinds of text: cut the quad in proportion to the characters
            total, pos, spans = sum(len(t) for _, t in parts) + len(parts) - 1, 0, []
            for _, t in parts:
                spans.append((pos / total, (pos + len(t)) / total))
                pos += len(t) + 1
        for (tag, text), (f0, f1) in zip(parts, spans):
            q = slice_quad(quad, f0, f1)
            lines.append(dict(text=text, label=tag, quad=np.round(q, 1).tolist(), bbox=bbox_of([q]), curved=False,
                              ocr_text=ob["text"], ocr_conf=round(ob["conf"], 3), split_estimated=len(parts) > 1))
    if missing > 0.25 * len(ocr):
        problems.append(f"the model's answer skipped {missing} of {len(ocr)} OCR boxes")
    if changed > 0.3 * len(ocr):
        problems.append(f"model text differs a lot from the OCR text on {changed} of {len(ocr)} boxes (OCR may be poor on this flyer)")
    for m in llm.get("missed_text") or []:
        if isinstance(m, dict) and m.get("text"):
            (problems if m.get("tag") in CORE_TAGS else notes).append(f"OCR missed {m.get('tag')}: {m.get('text')!r}")
    if not any(l["label"] == "title" for l in lines):
        problems.append("no line was tagged title")
    day_norm, time_norm, loc_norm = build_event(llm, problems, notes)
    if not any(l["label"] == "day" for l in lines) and not day_norm.get("recurring"):
        notes.append("no date line found")
    lines = reading_order(merge_lines(lines, merge_gap))
    words = []
    for k, l in enumerate(lines, 1):
        l["id"] = l["group"] = k
        words += words_of(l["text"], l["quad"], l["label"], k)
    fields = {}
    for tag in ("title", "description", "location", "day", "time", "contact"):
        ls = [l for l in lines if l["label"] == tag]
        fields[tag] = dict(text=" ".join(l["text"] for l in ls), bbox=bbox_of([l["quad"] for l in ls]) if ls else None,
                           lines=[dict(text=l["text"], bbox=l["bbox"], quad=l["quad"], curved=False) for l in ls])
    fields["day"]["normalized"], fields["time"]["normalized"], fields["location"]["normalized"] = day_norm, time_norm, loc_norm
    rec = dict(image="images/" + item["name"], width=W, height=H, source="web", source_file=item["source"], ref_date=ref,
               has_description=bool(fields["description"]["text"]), fields=fields, contact_text=fields["contact"]["text"],
               words=words, lines=lines, review=dict(notes=notes))
    return rec, problems, notes


# ----------------------------------------------------------------------------------------------- previews
def _label(img, text, org, color, scale):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)           # dark outline, no filled banner: the text stays readable
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_preview(rec, item, path):
    img = read_image(item["path"])
    scale = max(0.4, min(img.shape[:2]) / 1100)
    for l in rec["lines"]:
        pts = np.round(np.array(l["quad"])).astype(np.int32)
        col = TAG_COLORS.get(l["label"], (0, 0, 0))
        cv2.polylines(img, [pts], True, col, 1, cv2.LINE_AA)                                             # thin: you can see the text under it
        _label(img, f"{l['id']} {l['label']}", (int(pts[:, 0].min()), max(int(pts[:, 1].min()) - 3, 10)), col, scale)
    cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(path))


def draw_ocr_preview(boxes, item, path):
    img = read_image(item["path"])
    scale = max(0.4, min(img.shape[:2]) / 1100)
    for i, b in enumerate(boxes):
        pts = np.round(np.array(b["box"])).astype(np.int32)
        cv2.polylines(img, [pts], True, (0, 220, 255), 1, cv2.LINE_AA)
        _label(img, f"{i} {b['conf']:.2f}", (int(pts[:, 0].min()), max(int(pts[:, 1].min()) - 3, 10)), (0, 220, 255), scale)
    cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(path))


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="folder with the scraped flyers (sub-folders are searched too)")
    ap.add_argument("--out", default="flyer_real", help="output dataset folder")
    ap.add_argument("--ref-date", default=date.today().isoformat(), help="what 'today' is for flyers that print no year (YYYY-MM-DD)")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--limit", type=int, help="only the first N flyers (smoke test)")
    ap.add_argument("--workers", type=int, default=1, help="flyers in flight at once (OCR itself runs one at a time)")
    ap.add_argument("--max-side", type=int, default=2000, help="shrink flyers whose longest side is bigger than this")
    ap.add_argument("--min-conf", type=float, default=0.10, help="drop OCR boxes with less confidence than this")
    ap.add_argument("--split", default="0.8,0.1,0.1", help="train,val,test fractions")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--keep-flagged", action="store_true", help="put flyers that failed a check into annotations.jsonl anyway")
    ap.add_argument("--preview", type=int, default=0, help="draw boxes + tags on N random flyers into preview/")
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--ocr", choices=["easyocr", "rapid"], default="easyocr", help="which OCR engine finds the text boxes")
    ap.add_argument("--ocr-text-thr", type=float, help="EasyOCR text_threshold (default %s; lower = finds more text)" % OCR_DEFAULTS["text_thr"])
    ap.add_argument("--ocr-low-text", type=float, help="EasyOCR low_text (default %s; lower = finds more / bigger boxes)" % OCR_DEFAULTS["low_text"])
    ap.add_argument("--ocr-mag", type=float, help="EasyOCR mag_ratio: enlarge the image before detecting (default %s)" % OCR_DEFAULTS["mag"])
    ap.add_argument("--ocr-only", action="store_true", help="only run the OCR and draw its boxes into preview_ocr/ (free: no API calls)")
    ap.add_argument("--merge-gap", type=float, default=0.6, help="join neighbouring boxes of the same tag on one row if the gap is <= this x letter height (0 = never)")
    args = ap.parse_args()

    ref = date.fromisoformat(args.ref_date).isoformat()
    fr = [float(x) for x in args.split.split(",")]
    if len(fr) != 3 or abs(sum(fr) - 1) > 1e-6:
        sys.exit("--split must be three fractions that add up to 1, e.g. 0.8,0.1,0.1")
    out = Path(args.out)
    (out / "_cache").mkdir(parents=True, exist_ok=True)
    print(f"Preparing images from {args.images} ...")
    items = prepare_images(args.images, out, args.max_side)
    if args.limit:
        items = items[:args.limit]
    if not items:
        sys.exit("No readable images found.")
    if args.ocr_only:
        ocr = make_ocr(args.ocr, False if args.no_gpu else None, args.ocr_text_thr, args.ocr_low_text, args.ocr_mag)
        (out / "preview_ocr").mkdir(exist_ok=True)
        pool = random.Random(args.seed).sample(items, min(args.preview or 10, len(items)))
        for it in pool:
            boxes = [b for b in ocr(it["path"]) if b["conf"] >= args.min_conf]
            draw_ocr_preview(boxes, it, out / "preview_ocr" / it["name"])
            print(f"{it['name']}: {len(boxes)} boxes")
        print(f"Look at {out / 'preview_ocr'}  (yellow boxes; the number is the OCR confidence). Missing text? try --ocr rapid or lower --ocr-text-thr / --ocr-low-text.")
        return
    key, base = api_cfg()
    sig = ocr_signature(args.ocr, args.ocr_text_thr, args.ocr_low_text, args.ocr_mag, args.min_conf)
    todo = [it for it in items if not cache_ok(out / "_cache" / (it["name"] + ".json"), sig)]
    print(f"{len(items)} flyers, {len(items) - len(todo)} already cached, {len(todo)} to do (model {args.model}, reference date {ref})")
    ctx = dict(cache_dir=out / "_cache", ocr_lock=threading.Lock(), sig=sig, min_conf=args.min_conf, ref=ref, base=base, key=key, model=args.model,
               ocr=make_ocr(args.ocr, False if args.no_gpu else None, args.ocr_text_thr, args.ocr_low_text, args.ocr_mag) if todo else None)

    done, failed, spent, lock = [0], [], [0.0], threading.Lock()

    def job(item):
        try:
            res = process_one(item, ctx)
            u = res.get("usage") or {}
            with lock:
                done[0] += 1
                spent[0] += ((u.get("prompt_tokens") or 0) * PRICE_IN + (u.get("completion_tokens") or 0) * PRICE_OUT) / 1e6
                print(f"[{done[0]:>4}/{len(todo)}] {item['name']}  {len(res['ocr'])} boxes  tokens in/out {u.get('prompt_tokens')}/{u.get('completion_tokens')}"
                      f"  spent ${spent[0]:.3f}", flush=True)
        except Exception as e:
            with lock:
                done[0] += 1
                failed.append((item["name"], repr(e)[:200]))
                print(f"[{done[0]:>4}/{len(todo)}] {item['name']}  FAILED {e!r}"[:300], flush=True)
    if todo:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            list(ex.map(job, todo))

    # ---- assemble (free: works from the cache)
    kept, flagged, rows, tokens = [], [], [], [0, 0]
    for it in items:
        cp = out / "_cache" / (it["name"] + ".json")
        if not cache_ok(cp, sig):
            rows.append([it["name"], it["source"], "FAILED", "no cached answer (the call failed; run again)", ""])
            continue
        cached = json.loads(cp.read_text(encoding="utf-8"))
        tokens[0] += (cached.get("usage") or {}).get("prompt_tokens") or 0
        tokens[1] += (cached.get("usage") or {}).get("completion_tokens") or 0
        rec, problems, notes = assemble(it, cached, ref, args.merge_gap)
        status = "ok" if not problems else "flagged"
        rows.append([it["name"], it["source"], status, " | ".join(problems), " | ".join(notes)[:1500]])
        if rec is None:
            continue
        rec["review"]["problems"] = problems
        (kept if (not problems or args.keep_flagged) else flagged).append((it, rec))

    rng = random.Random(args.seed)
    order = sorted(range(len(kept)), key=lambda i: kept[i][1]["image"])
    rng.shuffle(order)
    n = len(kept)
    n_val, n_test = round(n * fr[1]), round(n * fr[2])
    for rank, i in enumerate(order):
        kept[i][1]["split"] = "val" if rank < n_val else "test" if rank < n_val + n_test else "train"
    for _, rec in flagged:
        rec["split"] = "train"
    kept.sort(key=lambda x: x[1]["image"])

    def dump(path, recs):
        with open(path, "w", encoding="utf-8") as f:
            for _, r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    dump(out / "annotations.jsonl", kept)
    dump(out / "annotations_review.jsonl", flagged)
    with open(out / "review.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["image", "source_file", "status", "problems", "notes"])
        w.writerows(rows)

    if args.preview:
        (out / "preview").mkdir(exist_ok=True)
        pool = kept + flagged
        for it, rec in random.Random(args.seed).sample(pool, min(args.preview, len(pool))):
            draw_preview(rec, it, out / "preview" / it["name"])

    # ---- report
    tag_counts = {t: sum(l["label"] == t for _, r in kept for l in r["lines"]) for t in TAGS}
    splits = {s: sum(r["split"] == s for _, r in kept) for s in ("train", "val", "test")}
    print("\n" + "=" * 70)
    print(f"annotations.jsonl: {len(kept)} flyers  {splits}   |   {len(flagged)} flagged -> annotations_review.jsonl   |   {len(failed)} calls failed")
    print("lines per tag:", tag_counts)
    print(f"tokens in/out so far: {tokens[0]:,} / {tokens[1]:,}  (about ${(tokens[0] * PRICE_IN + tokens[1] * PRICE_OUT) / 1e6:.2f} at ${PRICE_IN}/${PRICE_OUT} per 1M)")
    reasons = {}
    for r in rows:
        for p in filter(None, r[3].split(" | ")):
            k = re.sub(r"['\"].*|\d{4}-\d{2}-\d{2}|\d+", "#", p)[:60]
            reasons[k] = reasons.get(k, 0) + 1
    for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])[:8]:
        print(f"   flagged because: {k}  x{v}")
    if failed:
        print("failed (run the same command again to retry only these):")
        for nme, e in failed[:10]:
            print("  ", nme, e)
    print("Next: open preview/ and review.csv, then set DATA_PATH = ['./flyer_dataset', './%s'] in Flyer_Classification.py" % out.name)


if __name__ == "__main__":
    main()


'''
VER 2
'''

# #!/usr/bin/env python3
# """Turn a folder of scraped flyer images into a training set in the same format as your generated flyer_dataset
# (an images/ folder + annotations.jsonl), using an OCR engine for the text-line boxes and an LLM for the labels.

# WHY TWO TOOLS: your three models train on PIXEL-ACCURATE text-line boxes (quads). Language models cannot give boxes that
# precise, so the OCR engine (EasyOCR) finds the lines and their boxes, and the LLM (protected.gpt-5.6-luna) looks at the flyer
# plus the numbered OCR lines and (a) tags each line title / day / time / location / contact / description / other, fixing OCR
# misreads, and (b) reads the date, time and recurrence information (multi-day events, "Every Friday", ...).

# SETUP (PowerShell):
#     python -m pip install easyocr requests opencv-python numpy        (EasyOCR downloads its models on first use)
#     $env:TAMUS_AI_CHAT_API_KEY = "YOUR_API_KEY_HERE"
#     $env:TAMUS_AI_CHAT_API_ENDPOINT = "https://chat-api.tamu.ai"

# RUN:
#     0) (no API calls, free) compare the OCR presets on a few flyers and pick the one that boxes the most text:
#         python make_annotations.py --images scraped_flyers --out flyer_real --limit 5 --ocr-debug 5
#        -> flyer_real/ocr_debug/<flyer>__<preset>.jpg  (green box = confident, red = unsure)
#     1) smoke test on 5 flyers, then open flyer_real/preview/ and check that the coloured boxes and tags look right
#         python make_annotations.py --images scraped_flyers --out flyer_real --ref-date 2026-11-17 --limit 5 --preview 5 --ocr-preset sensitive
#        (the picture has a side panel listing every box; black rectangles are text the model SAW but the OCR did NOT box)
#     2) everything (safe to stop and re-run: finished flyers are cached in flyer_real/_cache and are not paid for twice)
#         python make_annotations.py --images scraped_flyers --out flyer_real --ref-date 2026-11-17 --workers 4 --preview 30

# OUTPUT in --out:
#     images/web_<id>.jpg          the flyers (EXIF rotation applied, longest side <= --max-side), ASCII file names
#     annotations.jsonl            the flyers that passed the automatic checks
#     annotations_review.jsonl     flyers that failed a check (see review.csv for why); excluded unless --keep-flagged
#     review.csv                   one row per flyer with its problems and notes
#     preview/                     pictures with the boxes and tags drawn on, for spot checks
#     _cache/                      raw OCR + LLM answers (re-building annotations.jsonl from them costs nothing)

# USE IT FOR TRAINING: in Flyer_Classification.py set
#     DATA_PATH = ['./flyer_dataset', './flyer_real']        (the loader takes a list of folders)
# """
# import argparse
# import base64
# import csv
# import difflib
# import hashlib
# import json
# import random
# import re
# import sys
# import threading
# import time
# from concurrent.futures import ThreadPoolExecutor
# from datetime import date, datetime
# from pathlib import Path

# import cv2
# import numpy as np
# import requests

# # ----------------------------------------------------------------------------------------------- settings
# MODEL = "protected.gpt-5.6-luna"
# PRICE_IN, PRICE_OUT = 0.20, 1.20                 # $ per 1M tokens (input, output) for the cost estimate
# OCR_LANGS = ["en"]
# MAX_BOXES = 150                                  # keep the 150 most confident OCR boxes of a flyer
# # EasyOCR settings.  The defaults (text_threshold 0.7, ycenter_ths 0.5, ...) are tuned for plain printed text and are the main reason
# # decorative / script / neon lettering gets no box at all, and why stacked lines get glued into one tall box.
# #   text_threshold / low_text   lower = the detector also fires on weak, stylised letters
# #   mag_ratio                   >1 enlarges the flyer before detection (thin or small lettering)
# #   ycenter_ths                 two boxes whose centres are less than this x text-height apart count as ONE row (0.5 glues stacked lines)
# #   width_ths                   boxes on a row closer than this x text-height are glued together (kept low: joining is done later, once the tags are known)
# OCR_PRESETS = {
#     "default": {},                                           # EasyOCR as it comes (what the first smoke test used)
#     "sensitive": dict(text_threshold=0.5, low_text=0.3, link_threshold=0.4, mag_ratio=1.5, min_size=10,
#                       ycenter_ths=0.3, height_ths=0.6, width_ths=0.4, add_margin=0.05, contrast_ths=0.3),
#     "sensitive2x": dict(text_threshold=0.4, low_text=0.25, link_threshold=0.4, mag_ratio=2.0, canvas_size=3200, min_size=10,
#                         ycenter_ths=0.3, height_ths=0.6, width_ths=0.4, add_margin=0.05, contrast_ths=0.3),
# }
# CHAR_ASPECT = (0.18, 1.6)                        # width / (height x characters) of ONE printed line; outside this the text cannot belong to that box
# TAGS = ["title", "description", "location", "day", "time", "contact", "other"]      # same names as TAGS in Flyer_DataLoader.py
# CORE_TAGS = ("title", "day", "time", "location")
# IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
# TAG_COLORS = {"title": (0, 0, 255), "day": (0, 160, 0), "time": (200, 120, 0), "location": (200, 0, 200),
#               "contact": (0, 140, 255), "description": (160, 160, 0), "other": (130, 130, 130)}       # BGR, for the preview pictures

# PROMPT = """You are building training data for a system that reads event flyers.
# You get ONE flyer image and a numbered list of text boxes that an OCR engine found on it (id, the text it read, where the box is:
# x/y of its centre, its width and height, as % of the image, and the OCR confidence). The OCR text can contain mistakes.

# TASK A - for EVERY OCR box (every id from 0 to {N_LAST}, once each, in order) give its tag and its text.
# Text = exactly as PRINTED on the flyer (keep capitalisation, punctuation, symbols). Only correct OCR mistakes you can clearly see in the image.
# Never add words that are not in that box, never reword, never merge boxes.
# A box can only hold the text that is inside ITS OWN area (a box 4% wide cannot hold twelve letters). If the OCR text of a box is garbled and
# you cannot clearly read the printed text inside that exact area (artwork, texture, logo, handwriting), keep the OCR text unchanged and tag it other.
# Never move words from a neighbouring box into it.
# A box can be just PART of a printed line (OCR cuts widely letter-spaced text into pieces) or, rarely, two lines. Tag each box by what ITS text is,
# but use the whole flyer to decide: a series / party / brand name that is part of the event's name ("PLUTO SATURDAYS") is title even if it
# contains a weekday word.
# Tags:
#   title        the event's name / headline: every line of it, including a subtitle or tagline that belongs to the name.
#   day          anything that says WHEN by date: weekday, date, month, year, date ranges, and repetition phrases such as
#                "Every Friday", "Saturdays", "First Thursday of every month", "Weekly".
#   time         start / end / doors times ("7 PM", "6:30-8:30 PM", "Doors 6 | Show 7", "Noon").
#   location     where it happens: venue, room, street address, city / state / zip; for online events the platform and join link (Zoom, YouTube Live...).
#   contact      phone numbers, e-mail addresses, websites, social handles, RSVP / ticket / registration links, "contact Jane Doe".
#   description  other text about the event itself: what happens, who or what is featured, performers / speakers, agenda, price / admission,
#                age limits, food, dress code, "all welcome".
#   other        decoration and anything not about the event: bullets, dividers, logos, sponsor or organiser brand names, watermarks, photo credits,
#                stray symbols or fragments from artwork, text you cannot read.
# If ONE box mixes two kinds of text (e.g. "SAT OCT 10 | 7 PM"), split it into parts in reading order, each with its own tag and text.
# Almost every box is a single part.

# TASK B - read the flyer as a whole and fill "event". Use null / false / [] when the flyer does not say.
# DATE
#   first_date     YYYY-MM-DD of the first day. A printed year always wins. If no year is printed, use the reference date {REF}: take the earliest date
#                  on or after it; if a weekday is printed with the date, take the first such year in which that date really falls on that weekday.
#                  Add "year not printed" to "uncertain" when you had to choose.
#   printed_weekday  the weekday exactly as printed next to the date ("Sat", "Tuesday"), or null. Do NOT compute it.
#   kind           "single" one date | "range" ONE event over consecutive days ("Oct 10-12", "Fri-Sun, June 6-8", "Dec 30 - Jan 2")
#                  | "multiple" separate dates ("Oct 3, 10 and 17") | "recurring" it repeats | "none" no date printed.
#   end_date       range only: the LAST day (carry month / year across the boundary).
#   extra_dates    multiple only: the other printed dates (never invent any).
#   recurring      true if the flyer says the event repeats ("Every Friday", "Fridays", "weekly", "every other Tuesday", "first Thursday of every month", "daily", "Mon-Fri").
#   frequency      "daily" | "weekly" | "biweekly" | "monthly" | "yearly" | "other" (recurring only).  "Mon-Fri" = weekly with weekdays Monday..Friday.
#   weekdays       full English names of the weekdays it repeats on, if stated.   ordinals: "first" | "second" | "third" | "fourth" | "last" if stated.
#   until          the last date of the series if printed, else null.
#   For a recurring event first_date stays null unless the flyer prints a start date ("starting Oct 3"). NEVER make a date up from a weekday alone.
# TIME (24-hour HH:MM)
#   start_24h      when the event STARTS (the show / start time), NOT the doors time. If only a doors time is printed, start_24h is null.
#   end_24h        only if an end time is printed ("until late" -> null). Do not guess.      doors_24h: the doors / check-in time if printed.
#   "7-9 PM" -> 19:00 and 21:00 (the PM applies to both). Noon = 12:00, midnight = 00:00.
#   Several start times ("2 PM & 7 PM"): earliest in start_24h, the rest in extra_starts.      "All day": all_day true, times null.
#   If AM/PM is not printed choose the most plausible and add "am/pm assumed" to "uncertain".
# virtual          true only if the event is online-only.
# is_event_flyer   false if the image is not an announcement of an event.
# missed_text      text that is clearly readable on the flyer but not inside ANY OCR box: [{"tag": ..., "text": ..., "box": [x0, y0, x1, y1]}], else [].
#                  box = where that text is, in % of the image (approximate; it is only used to draw a review picture).

# Return ONLY this JSON object (no markdown, no commentary):
# {
#   "is_event_flyer": true,
#   "lines": [ {"id": 0, "parts": [ {"tag": "title", "text": "..."} ]}, ... ],
#   "missed_text": [],
#   "event": {
#     "date": {"first_date": null, "end_date": null, "printed_weekday": null, "kind": "none", "extra_dates": [],
#              "recurring": false, "frequency": null, "weekdays": [], "ordinals": [], "until": null},
#     "time": {"start_24h": null, "end_24h": null, "doors_24h": null, "extra_starts": [], "all_day": false},
#     "virtual": false
#   },
#   "uncertain": []
# }

# OCR boxes:
# {OCR_LINES}"""


# # ----------------------------------------------------------------------------------------------- geometry (exact copies of the helpers in Flyer_DataLoader.py)
# def _rect(c, u, v, w, h):
#     # rectangle with centre c, text direction u (unit), perpendicular v, width w, height h -> (tl, tr, br, bl)
#     return np.array([c - u * w / 2 - v * h / 2, c + u * w / 2 - v * h / 2, c + u * w / 2 + v * h / 2, c - u * w / 2 + v * h / 2], np.float32)


# def canonical_from_box(box):
#     # a rotated rectangle (4 points, any order) -> quad in reading direction
#     box = np.asarray(box, np.float32)
#     c = box.mean(0)
#     e1, e2 = box[1] - box[0], box[2] - box[1]
#     l1, l2 = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
#     if max(l1, l2) / max(min(l1, l2), 1e-6) >= 1.25:          # clearly longer one way: that is the text direction
#         u_vec, h = (e1, l2) if l1 >= l2 else (e2, l1)
#     else:                                                      # roughly square (a single letter): assume upright
#         u_vec, h = (e1, l2) if abs(e1[0]) >= abs(e2[0]) else (e2, l1)
#     w = float(np.linalg.norm(u_vec))
#     u = u_vec / max(w, 1e-6)
#     if u[0] < 0:
#         u = -u
#     v = np.array([-u[1], u[0]], np.float32)
#     return _rect(c, u, v, w, h)


# def slice_quad(q, f0, f1):
#     """the piece of a quad between fractions f0 and f1 of its length"""
#     q = np.asarray(q, float)
#     top = lambda t: q[0] + (q[1] - q[0]) * t
#     bot = lambda t: q[3] + (q[2] - q[3]) * t
#     return np.array([top(f0), top(f1), bot(f1), bot(f0)])


# def bbox_of(quads):
#     pts = np.concatenate([np.asarray(q, float).reshape(-1, 2) for q in quads])
#     x0, y0 = pts.min(0)
#     x1, y1 = pts.max(0)
#     return [int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))]


# def reading_order(lines):
#     """top to bottom, left to right inside a row"""
#     rows = []
#     for l in sorted(lines, key=lambda l: (l["bbox"][1] + l["bbox"][3]) / 2):
#         cy, h = (l["bbox"][1] + l["bbox"][3]) / 2, l["bbox"][3] - l["bbox"][1]
#         if rows and abs(cy - rows[-1]["cy"]) < 0.5 * max(h, rows[-1]["h"]):
#             rows[-1]["items"].append(l)
#         else:
#             rows.append(dict(cy=cy, h=h, items=[l]))
#     return [l for r in rows for l in sorted(r["items"], key=lambda l: l["bbox"][0])]


# def box_xyxy(box):
#     pts = np.asarray(box, float).reshape(-1, 2)
#     x0, y0 = pts.min(0)
#     x1, y1 = pts.max(0)
#     return float(x0), float(y0), float(x1), float(y1)


# def fits_box(text, quad):
#     """Can this text be ONE printed line inside this box?  Real lines are roughly 0.3-0.9 box-heights wide per character.
#     'keeping this' (12 letters) in a box 36 px wide and 18 px high is 0.17 -> impossible: the OCR box and the text are not the same thing."""
#     n = len((text or "").strip())
#     if n == 0:
#         return False
#     if n == 1:
#         return True
#     q = np.asarray(quad, float)
#     w, h = float(np.linalg.norm(q[1] - q[0])), float(np.linalg.norm(q[3] - q[0]))
#     return CHAR_ASPECT[0] <= w / max(h * n, 1e-6) <= CHAR_ASPECT[1]


# def drop_nested(boxes, frac=0.8):
#     """EasyOCR can return a box AND a smaller box inside it (duplicate, or a tall 'stacked lines' box plus one of its parts).
#     Training on both gives the detector contradicting targets.  Keep one: for near-equal boxes the more confident; otherwise the big one
#     only if its text could really be one line, else the small one."""
#     info = []
#     for b in boxes:
#         x0, y0, x1, y1 = box_xyxy(b["box"])
#         info.append((x0, y0, x1, y1, max((x1 - x0) * (y1 - y0), 1e-6)))
#     drop = set()
#     for i in range(len(boxes)):
#         for j in range(i + 1, len(boxes)):
#             if i in drop or j in drop:
#                 continue
#             a, b = info[i], info[j]
#             iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
#             if iw <= 0 or ih <= 0:
#                 continue
#             small, big = (i, j) if a[4] <= b[4] else (j, i)
#             if iw * ih / info[small][4] < frac:
#                 continue
#             if info[small][4] / info[big][4] > 0.6:
#                 drop.add(i if boxes[i]["conf"] < boxes[j]["conf"] else j)
#             elif fits_box(boxes[big]["text"], canonical_from_box(boxes[big]["box"])):
#                 drop.add(small)
#             else:
#                 drop.add(big)
#     return [b for k, b in enumerate(boxes) if k not in drop]


# def _line_geo(l):
#     q = np.asarray(l["quad"], float)
#     w, h = float(np.linalg.norm(q[1] - q[0])), float(np.linalg.norm(q[3] - q[0]))
#     u = (q[1] - q[0]) / max(w, 1e-6)
#     return q, w, h, u


# def _can_join(a, b, everyone, max_gap):
#     if a["label"] != b["label"] or a["label"] == "other" or a.get("split_estimated") or b.get("split_estimated"):
#         return False
#     qa, _, ha, ua = _line_geo(a)
#     qb, _, hb, ub = _line_geo(b)
#     if abs(ua[1]) > 0.05 or abs(ub[1]) > 0.05:                       # only upright lines
#         return False
#     if not 0.7 <= ha / max(hb, 1e-6) <= 1.43:
#         return False
#     ax0, ay0, ax1, ay1 = box_xyxy(qa)
#     bx0, by0, bx1, by1 = box_xyxy(qb)
#     h = max(ha, hb)
#     if abs((ay0 + ay1) / 2 - (by0 + by1) / 2) > 0.3 * h:
#         return False
#     gap = bx0 - ax1
#     if not -0.2 * h <= gap <= max_gap * h:
#         return False
#     gy0, gy1 = min(ay0, by0), max(ay1, by1)
#     for c in everyone:                                                # something else (another tag) sits between them: they are not one line
#         if c is a or c is b:
#             continue
#         cx0, cy0, cx1, cy1 = box_xyxy(c["quad"])
#         if cx0 < bx0 and cx1 > ax1 and min(cy1, gy1) - max(cy0, gy0) > 0.3 * h:          # (boxes that merely touch the row do not count)
#             return False
#     return True


# def merge_fragments(lines, max_gap):
#     """OCR cuts one printed line into pieces wherever the letters are spaced out ('9' 'PM' | '2 AM', 'ALL' 'BLACK' 'ATTIRE').
#     Once the tags are known, neighbours on the same row with the same tag, a similar height, a small gap and nothing in the gap are
#     joined again, so the dataset holds whole lines like your generated flyers do.  (Different tags are never joined: 'DOORS OPEN 8:30PM'
#     and '2040 N MILWAUKEE' sit on one row 0.7 heights apart and must stay two lines.)  lines must be in reading order."""
#     if max_gap <= 0:
#         return lines, 0
#     out, n = [], 0
#     for l in lines:
#         if out and _can_join(out[-1], l, lines, max_gap):
#             a = out[-1]
#             x0, y0, x1, y1 = box_xyxy(np.concatenate([np.asarray(a["quad"], float), np.asarray(l["quad"], float)]))
#             quad = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
#             out[-1] = dict(a, text=a["text"] + " " + l["text"], quad=np.round(quad, 1).tolist(), bbox=bbox_of([quad]),
#                            ocr_text=a["ocr_text"] + " " + l["ocr_text"], ocr_conf=min(a["ocr_conf"], l["ocr_conf"]),
#                            merged_from=a.get("merged_from", 1) + 1)
#             n += 1
#         else:
#             out.append(l)
#     return out, n


# # ----------------------------------------------------------------------------------------------- images + OCR
# def read_image(path):
#     data = np.fromfile(str(path), np.uint8)             # imdecode(fromfile) also works with non-ASCII Windows paths
#     return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


# def prepare_images(src_dir, out_dir, max_side):
#     """copies every readable, non-duplicate flyer to out/images/web_<hash>.jpg -> list of dicts"""
#     img_dir = Path(out_dir) / "images"
#     img_dir.mkdir(parents=True, exist_ok=True)
#     items, seen, skipped = [], set(), []
#     for p in sorted(q for q in Path(src_dir).rglob("*") if q.suffix.lower() in IMAGE_EXTS):
#         raw = np.fromfile(str(p), np.uint8)
#         key = hashlib.sha1(raw.tobytes()).hexdigest()[:10]
#         if key in seen:
#             skipped.append(f"{p.name}: duplicate")
#             continue
#         seen.add(key)
#         name, dst = f"web_{key}.jpg", img_dir / f"web_{key}.jpg"
#         img = read_image(dst) if dst.exists() else cv2.imdecode(raw, cv2.IMREAD_COLOR)
#         if img is None:
#             skipped.append(f"{p.name}: cannot be read")
#             continue
#         if not dst.exists():
#             h, w = img.shape[:2]
#             s = max_side / max(h, w)
#             if s < 1:
#                 img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
#             cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(dst))
#         items.append(dict(name=name, path=str(dst), w=img.shape[1], h=img.shape[0], source=p.name))
#     for s in skipped:
#         print("  skipped", s)
#     return items


# def make_reader(gpu=None):
#     try:
#         import easyocr
#     except ImportError:
#         sys.exit("EasyOCR is not installed:  python -m pip install easyocr")
#     if gpu is None:
#         try:
#             import torch
#             gpu = torch.cuda.is_available()
#         except Exception:
#             gpu = False
#     return easyocr.Reader(OCR_LANGS, gpu=gpu)


# def run_ocr(reader, path, kwargs):
#     """-> [{"box": 4 corner points, "text": str, "conf": float}]  ALL boxes, nothing filtered (the image goes in as an array,
#     so non-ASCII Windows paths are no problem)"""
#     out = []
#     for box, text, conf in reader.readtext(read_image(path), **kwargs):
#         text = (text or "").strip()
#         if text:
#             out.append(dict(box=[[float(x), float(y)] for x, y in box], text=text, conf=float(conf)))
#     return out


# def make_ocr(gpu=None, kwargs=None):
#     """-> function(image_path) -> raw OCR boxes.  The EasyOCR models are only loaded when the first flyer needs OCR.
#     (swap this out to use another OCR engine; PaddleOCR or docTR are the usual next step if tuned EasyOCR still misses stylised text)"""
#     state = {}

#     def run(path):
#         if "reader" not in state:
#             state["reader"] = make_reader(gpu)
#         return run_ocr(state["reader"], path, kwargs or {})
#     return run


# def fingerprint(*parts):
#     return hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:8]


# def clean_boxes(raw, H, min_conf, keep_big):
#     """raw OCR -> the boxes that go to the model.  A box is dropped for low RECOGNITION confidence only if it is small: a big box
#     with a low confidence is usually real decorative lettering that the OCR cannot read, and the model can."""
#     kept = []
#     for b in raw:
#         x0, y0, x1, y1 = box_xyxy(b["box"])
#         if x1 - x0 < 4 or y1 - y0 < 4:
#             continue
#         if b["conf"] >= min_conf or (y1 - y0) / H >= keep_big:
#             kept.append(b)
#     kept = drop_nested(kept)
#     if len(kept) > MAX_BOXES:
#         keep = sorted(sorted(range(len(kept)), key=lambda i: -kept[i]["conf"])[:MAX_BOXES])
#         kept = [kept[i] for i in keep]
#     return kept


# # ----------------------------------------------------------------------------------------------- the LLM call
# _state = dict(temperature=0)


# def api_cfg():
#     import os
#     key = os.environ.get("TAMUS_AI_CHAT_API_KEY")
#     if not key:
#         sys.exit('Set TAMUS_AI_CHAT_API_KEY first ($env:TAMUS_AI_CHAT_API_KEY = "..." in PowerShell).')
#     return key, os.environ.get("TAMUS_AI_CHAT_API_ENDPOINT", "https://chat-api.tamu.ai").rstrip("/")


# def _extract_json(text):
#     text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
#     try:
#         return json.loads(text)
#     except json.JSONDecodeError:
#         m = re.search(r"\{.*\}", text, re.S)
#         if not m:
#             raise
#         return json.loads(m.group(0))


# def ask_llm(base, key, model, prompt, image_path):
#     """-> (parsed JSON, usage). Retries rate limits and unparsable answers; drops 'temperature' for models that refuse it."""
#     mime = "image/jpeg"
#     url = f"data:{mime};base64," + base64.b64encode(Path(image_path).read_bytes()).decode()
#     headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
#     attempt = 0
#     while True:
#         body = {"model": model, "stream": False,
#                 "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": url}}]}]}
#         if _state["temperature"] is not None:
#             body["temperature"] = _state["temperature"]
#         r = requests.post(f"{base}/api/chat/completions", headers=headers, json=body, timeout=400)
#         if r.status_code == 400 and "temperature" in body and "temperature" in r.text.lower():
#             _state["temperature"] = None
#             continue
#         if r.status_code in (429, 500, 502, 503, 504) and attempt < 4:
#             attempt += 1
#             time.sleep(2 ** attempt)
#             continue
#         if not r.ok:
#             raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
#         j = r.json()
#         content = j["choices"][0]["message"]["content"]
#         if isinstance(content, list):
#             content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
#         usage = j.get("usage") or {}
#         try:
#             return _extract_json(content or ""), usage
#         except json.JSONDecodeError:
#             attempt += 1
#             if attempt > 2:
#                 raise RuntimeError("the model did not return valid JSON: " + (content or "")[:200])


# def ocr_list(boxes, W, H):
#     rows = []
#     for i, b in enumerate(boxes):
#         pts = np.array(b["box"])
#         x0, y0 = pts.min(0)
#         x1, y1 = pts.max(0)
#         rows.append(f"[{i}] {json.dumps(b['text'], ensure_ascii=False)}   (centre x={100 * (x0 + x1) / 2 / W:.0f}%, y={100 * (y0 + y1) / 2 / H:.0f}%, "
#                     f"width={100 * (x1 - x0) / W:.1f}%, height={100 * (y1 - y0) / H:.1f}%, ocr_conf={b['conf']:.2f})")
#     return "\n".join(rows)


# def cache_file(ctx_or_dir, item, fp):
#     return Path(ctx_or_dir) / (f"{item['name']}.{fp}.json")


# def process_one(item, ctx):
#     """OCR + LLM for one flyer.  The model's answer is cached in _cache/<name>.<fp>.json, where fp changes whenever the OCR preset, the
#     prompt, the model, --min-conf, ... change, so a changed setting is never answered from stale results.  The raw OCR is cached
#     separately (_cache_ocr/), so a prompt change does not repeat the OCR."""
#     cache = cache_file(ctx["cache_dir"], item, ctx["fp"])
#     if cache.exists():
#         return json.loads(cache.read_text(encoding="utf-8"))
#     raw_path = cache_file(ctx["raw_dir"], item, ctx["ocr_fp"])
#     if raw_path.exists():
#         raw = json.loads(raw_path.read_text(encoding="utf-8"))
#     else:
#         with ctx["ocr_lock"]:
#             raw = ctx["ocr"](item["path"])
#         raw_path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
#     boxes = clean_boxes(raw, item["h"], ctx["min_conf"], ctx["keep_big"])
#     llm, usage = None, {}
#     if boxes:
#         prompt = PROMPT.replace("{N_LAST}", str(len(boxes) - 1)).replace("{REF}", ctx["ref"]).replace("{OCR_LINES}", ocr_list(boxes, item["w"], item["h"]))
#         llm, usage = ask_llm(ctx["base"], ctx["key"], ctx["model"], prompt, item["path"])
#     result = dict(ocr=boxes, n_raw=len(raw), llm=llm, usage=dict(prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens")),
#                   model=ctx["model"])
#     cache.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
#     return result


# # ----------------------------------------------------------------------------------------------- turning the answers into one annotation record
# def valid_iso(s):
#     if isinstance(s, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", s.strip()):
#         try:
#             return datetime.strptime(s.strip(), "%Y-%m-%d").date()
#         except ValueError:
#             return None
#     return None


# def valid_hhmm(s):
#     m = re.fullmatch(r"\s*([01]?\d|2[0-3]):([0-5]\d)\s*", s) if isinstance(s, str) else None
#     return f"{int(m.group(1)):02d}:{m.group(2)}" if m else None


# def words_of(text, quad, label, group):
#     out = []
#     n = max(len(text), 1)
#     for m in re.finditer(r"\S+", text):
#         q = slice_quad(quad, m.start() / n, m.end() / n)
#         out.append(dict(text=m.group(0), label=label, quad=np.round(q, 1).tolist(), bbox=bbox_of([q]), curved=False, line_group=group))
#     return out


# def build_event(llm, problems, notes):
#     ev = llm.get("event") if isinstance(llm.get("event"), dict) else {}
#     d, t = (ev.get("date") or {}), (ev.get("time") or {})
#     day = {}
#     first, end = valid_iso(d.get("first_date")), valid_iso(d.get("end_date"))
#     kind = d.get("kind") if d.get("kind") in ("single", "range", "multiple", "recurring", "none") else "none"
#     if d.get("first_date") and not first:
#         problems.append(f"first_date {d.get('first_date')!r} is not a valid date")
#     if first:
#         day.update(iso=first.isoformat(), weekday=first.strftime("%A"), month=first.strftime("%B"), day=first.day, year=first.year)
#         pw = d.get("printed_weekday")
#         if isinstance(pw, str) and kind in ("single", "range", "multiple") and pw.strip()[:3].lower() != first.strftime("%a").lower():
#             problems.append(f"flyer prints weekday {pw!r} but {first.isoformat()} is a {first.strftime('%A')}")
#     if end and first and end > first:
#         day["end_iso"] = end.isoformat()
#     elif d.get("end_date"):
#         problems.append(f"end_date {d.get('end_date')!r} is not after first_date")
#     extra = [x.isoformat() for x in map(valid_iso, d.get("extra_dates") or []) if x]
#     if extra:
#         day["extra_dates"] = extra
#     if d.get("recurring"):
#         day["recurring"] = True
#         wds = [w for w in (d.get("weekdays") or []) if isinstance(w, str)]
#         if "weekday" not in day and wds:
#             day["weekday"] = wds[0]
#         for k in ("frequency", "ordinals"):
#             if d.get(k):
#                 day[k] = d[k]
#         if wds:
#             day["weekdays"] = wds
#         if valid_iso(d.get("until")):
#             day["until"] = d["until"]
#         kind = "recurring"
#     day["kind"] = kind
#     tm = {}
#     for k in ("start_24h", "end_24h", "doors_24h"):
#         if t.get(k) and not valid_hhmm(t.get(k)):
#             problems.append(f"{k} {t.get(k)!r} is not HH:MM")
#         if valid_hhmm(t.get(k)):
#             tm[k] = valid_hhmm(t[k])
#     xs = [valid_hhmm(x) for x in (t.get("extra_starts") or [])]
#     if any(xs):
#         tm["extra_starts"] = [x for x in xs if x]
#     if t.get("all_day"):
#         tm["all_day"] = True
#     loc = {"kind": "virtual"} if ev.get("virtual") else {}
#     notes.extend(str(x) for x in (llm.get("uncertain") or []))
#     return day, tm, loc


# def assemble(item, cached, ref, merge_gap=1.0):
#     """-> (record or None, problems, notes)"""
#     ocr, llm = cached.get("ocr") or [], cached.get("llm")
#     problems, notes = [], []
#     if not ocr:
#         return None, ["the OCR found no text"], notes
#     if not isinstance(llm, dict):
#         return None, ["no usable answer from the model"], notes
#     if llm.get("is_event_flyer") is False:
#         problems.append("the model says this is not an event flyer")
#     answers = {}
#     for it in llm.get("lines") or []:
#         try:
#             answers[int(it.get("id"))] = it                       # "3" counts as 3
#         except (AttributeError, TypeError, ValueError):
#             pass
#     W, H = item["w"], item["h"]
#     lines, missing, changed = [], 0, 0
#     for i, ob in enumerate(ocr):
#         quad = canonical_from_box(ob["box"])
#         quad[:, 0], quad[:, 1] = np.clip(quad[:, 0], 0, W), np.clip(quad[:, 1], 0, H)
#         it, parts = answers.get(i), []
#         for p in (it or {}).get("parts") or []:
#             if isinstance(p, dict) and str(p.get("text") or "").strip():
#                 tag = p.get("tag") if p.get("tag") in TAGS else "other"
#                 parts.append((tag, str(p["text"]).strip()))
#         if not parts:
#             missing += 1
#             parts = [("other", ob["text"])]
#         joined = " ".join(t for _, t in parts)
#         if difflib.SequenceMatcher(None, ob["text"].casefold(), joined.casefold()).ratio() < 0.6:
#             changed += 1
#             notes.append(f"box {i}: OCR read {ob['text']!r}, model says {joined!r}")
#         untrusted = False
#         if len(parts) == 1 and not fits_box(parts[0][1], quad) and fits_box(ob["text"], quad):
#             # the model "read" more text than the box can hold (it moved words in from outside the box): keep what the OCR saw
#             notes.append(f"box {i}: model text {parts[0][1]!r} cannot fit the box; kept the OCR text {ob['text']!r} and tagged it other")
#             parts, untrusted = [("other", ob["text"])], True
#         if len(parts) == 1:
#             spans = [(0.0, 1.0)]
#         else:                                                  # one OCR box holds several kinds of text: cut the quad in proportion to the characters
#             total, pos, spans = sum(len(t) for _, t in parts) + len(parts) - 1, 0, []
#             for _, t in parts:
#                 spans.append((pos / total, (pos + len(t)) / total))
#                 pos += len(t) + 1
#         for (tag, text), (f0, f1) in zip(parts, spans):
#             q = slice_quad(quad, f0, f1)
#             lines.append(dict(text=text, label=tag, quad=np.round(q, 1).tolist(), bbox=bbox_of([q]), curved=False,
#                               ocr_text=ob["text"], ocr_conf=round(ob["conf"], 3), split_estimated=len(parts) > 1,
#                               text_trusted=not untrusted))
#     if missing > 0.25 * len(ocr):
#         problems.append(f"the model's answer skipped {missing} of {len(ocr)} OCR boxes")
#     if changed > 0.3 * len(ocr):
#         problems.append(f"model text differs a lot from the OCR text on {changed} of {len(ocr)} boxes (OCR may be poor on this flyer)")
#     missed = []
#     for m in llm.get("missed_text") or []:
#         if isinstance(m, dict) and m.get("text"):
#             (problems if m.get("tag") in CORE_TAGS else notes).append(f"OCR missed {m.get('tag')}: {m.get('text')!r}")
#             bx = m.get("box")
#             ok = isinstance(bx, (list, tuple)) and len(bx) == 4 and all(isinstance(v, (int, float)) for v in bx)
#             missed.append(dict(tag=m.get("tag"), text=str(m["text"]), box=[float(v) for v in bx] if ok else None))
#     if not any(l["label"] == "title" for l in lines):
#         problems.append("no line was tagged title")
#     day_norm, time_norm, loc_norm = build_event(llm, problems, notes)
#     if not any(l["label"] == "day" for l in lines) and not day_norm.get("recurring"):
#         notes.append("no date line found")
#     lines = reading_order(lines)
#     lines, n_merged = merge_fragments(lines, merge_gap)
#     if n_merged:
#         notes.append(f"joined {n_merged} OCR fragments into whole lines")
#     suspects = [l for l in lines if not l.get("split_estimated") and not fits_box(l["text"], l["quad"])]
#     for l in suspects:
#         l["text_trusted"] = False
#     core = [l for l in suspects if l["label"] in CORE_TAGS]
#     if core:
#         problems.append("text does not fit its box: " + "; ".join(repr(l["text"]) for l in core[:3]))
#     elif len(suspects) > 0.2 * len(lines):
#         problems.append(f"text does not fit its box on {len(suspects)} of {len(lines)} lines (OCR boxes and model text disagree)")
#     words = []
#     for k, l in enumerate(lines, 1):
#         l["id"] = l["group"] = k
#         words += words_of(l["text"], l["quad"], l["label"], k)
#     fields = {}
#     for tag in ("title", "description", "location", "day", "time", "contact"):
#         ls = [l for l in lines if l["label"] == tag]
#         fields[tag] = dict(text=" ".join(l["text"] for l in ls), bbox=bbox_of([l["quad"] for l in ls]) if ls else None,
#                            lines=[dict(text=l["text"], bbox=l["bbox"], quad=l["quad"], curved=False) for l in ls])
#     fields["day"]["normalized"], fields["time"]["normalized"], fields["location"]["normalized"] = day_norm, time_norm, loc_norm
#     rec = dict(image="images/" + item["name"], width=W, height=H, source="web", source_file=item["source"], ref_date=ref,
#                has_description=bool(fields["description"]["text"]), fields=fields, contact_text=fields["contact"]["text"],
#                words=words, lines=lines, review=dict(notes=notes, missed=missed, n_ocr_raw=cached.get("n_raw")))
#     return rec, problems, notes


# # ----------------------------------------------------------------------------------------------- previews
# def _ascii(s):
#     return str(s).encode("ascii", "replace").decode()


# def draw_preview(rec, item, path):
#     """the flyer with the boxes, plus a side panel that lists every box (id, tag, text) so no label has to be drawn on top of the lettering.
#     Black rectangles = text the model could read but the OCR did not box (approximate position, from the model)."""
#     img = read_image(item["path"])
#     H, W = img.shape[:2]
#     for l in rec["lines"]:
#         pts = np.round(np.array(l["quad"])).astype(np.int32)
#         col = TAG_COLORS.get(l["label"], (0, 0, 0))
#         cv2.polylines(img, [pts], True, col, 2)
#         x, y = int(pts[:, 0].min()), int(pts[:, 1].min())
#         label = str(l["id"])
#         (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
#         y0 = max(y - th - 5, 0)
#         cv2.rectangle(img, (x, y0), (x + tw + 4, y0 + th + 4), col, -1)
#         cv2.putText(img, label, (x + 2, y0 + th + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
#     missed = [m for m in rec["review"].get("missed", []) if m.get("box")]
#     for m in missed:
#         x0, y0, x1, y1 = m["box"]
#         p0, p1 = (int(x0 / 100 * W), int(y0 / 100 * H)), (int(x1 / 100 * W), int(y1 / 100 * H))
#         cv2.rectangle(img, p0, p1, (0, 0, 0), 2)
#         cv2.putText(img, "MISSED", (p0[0] + 2, p0[1] + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
#     rows = [(f"{l['id']:>2} {l['label']:<11} {_ascii(l['text'])[:36]}" + ("" if l.get("text_trusted", True) else "  (?)"),
#              TAG_COLORS.get(l["label"], (0, 0, 0))) for l in rec["lines"]]
#     rows += [(f"MISSED {m['tag']}: {_ascii(m['text'])[:30]}", (0, 0, 0)) for m in rec["review"].get("missed", [])]
#     panel_w, lh = 480, 18
#     canvas = np.full((max(H, lh * (len(rows) + 1) + 8), W + panel_w, 3), 255, np.uint8)
#     canvas[:H, :W] = img
#     for k, (t, col) in enumerate(rows):
#         cv2.putText(canvas, t, (W + 8, lh * (k + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
#     cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(path))


# def draw_raw_ocr(raw, item, preset, path):
#     """--ocr-debug: every raw OCR box of one preset (green = confident, red = unsure), nothing filtered"""
#     img = read_image(item["path"])
#     for b in raw:
#         pts = np.round(np.array(b["box"])).astype(np.int32)
#         c = float(np.clip(b["conf"], 0, 1))
#         col = (0, int(255 * c), int(255 * (1 - c)))
#         cv2.polylines(img, [pts], True, col, 2)
#         cv2.putText(img, f"{c:.2f}", (int(pts[:, 0].min()), max(int(pts[:, 1].min()) - 3, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
#     cv2.rectangle(img, (0, 0), (260, 22), (255, 255, 255), -1)
#     cv2.putText(img, f"{preset}: {len(raw)} boxes", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
#     cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(path))


# # ----------------------------------------------------------------------------------------------- main
# def main():
#     ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
#     ap.add_argument("--images", required=True, help="folder with the scraped flyers (sub-folders are searched too)")
#     ap.add_argument("--out", default="flyer_real", help="output dataset folder")
#     ap.add_argument("--ref-date", default=date.today().isoformat(), help="what 'today' is for flyers that print no year (YYYY-MM-DD)")
#     ap.add_argument("--model", default=MODEL)
#     ap.add_argument("--limit", type=int, help="only the first N flyers (smoke test)")
#     ap.add_argument("--workers", type=int, default=1, help="flyers in flight at once (OCR itself runs one at a time)")
#     ap.add_argument("--max-side", type=int, default=2000, help="shrink flyers whose longest side is bigger than this")
#     ap.add_argument("--min-conf", type=float, default=0.10, help="drop SMALL OCR boxes with less recognition confidence than this")
#     ap.add_argument("--keep-big", type=float, default=0.04, help="...but never drop a box whose height is at least this fraction of the image height "
#                     "(big + low confidence = decorative lettering the OCR cannot read)")
#     ap.add_argument("--ocr-preset", default="sensitive", choices=sorted(OCR_PRESETS), help="EasyOCR settings, see OCR_PRESETS")
#     ap.add_argument("--ocr-debug", type=int, default=0, help="draw the raw boxes of EVERY preset for the first N flyers into ocr_debug/, then stop (no API calls)")
#     ap.add_argument("--merge-gap", type=float, default=1.0, help="join same-tag fragments on one row if the gap is at most this x line height (0 = never join)")
#     ap.add_argument("--split", default="0.8,0.1,0.1", help="train,val,test fractions")
#     ap.add_argument("--seed", type=int, default=1)
#     ap.add_argument("--keep-flagged", action="store_true", help="put flyers that failed a check into annotations.jsonl anyway")
#     ap.add_argument("--preview", type=int, default=0, help="draw boxes + tags on N random flyers into preview/")
#     ap.add_argument("--no-gpu", action="store_true")
#     args = ap.parse_args()

#     ref = date.fromisoformat(args.ref_date).isoformat()
#     fr = [float(x) for x in args.split.split(",")]
#     if len(fr) != 3 or abs(sum(fr) - 1) > 1e-6:
#         sys.exit("--split must be three fractions that add up to 1, e.g. 0.8,0.1,0.1")
#     out = Path(args.out)
#     (out / "_cache").mkdir(parents=True, exist_ok=True)
#     print(f"Preparing images from {args.images} ...")
#     items = prepare_images(args.images, out, args.max_side)
#     if args.limit:
#         items = items[:args.limit]
#     if not items:
#         sys.exit("No readable images found.")
#     if args.ocr_debug:
#         (out / "ocr_debug").mkdir(exist_ok=True)
#         reader = make_reader(False if args.no_gpu else None)
#         for it in items[:args.ocr_debug]:
#             counts = []
#             for pname, kw in OCR_PRESETS.items():
#                 raw = run_ocr(reader, it["path"], kw)
#                 draw_raw_ocr(raw, it, pname, out / "ocr_debug" / f"{Path(it['name']).stem}__{pname}.jpg")
#                 counts.append(f"{pname}={len(raw)}")
#             print(it["name"], "  boxes:", "  ".join(counts))
#         print("pictures are in", out / "ocr_debug")
#         return
#     key, base = api_cfg()
#     kw = OCR_PRESETS[args.ocr_preset]
#     ocr_fp = fingerprint(kw, OCR_LANGS)
#     fp = fingerprint(ocr_fp, args.min_conf, args.keep_big, MAX_BOXES, args.model, PROMPT, ref, CHAR_ASPECT)
#     (out / "_cache_ocr").mkdir(exist_ok=True)
#     todo = [it for it in items if not cache_file(out / "_cache", it, fp).exists()]
#     print(f"{len(items)} flyers, {len(items) - len(todo)} already cached, {len(todo)} to do (model {args.model}, OCR preset {args.ocr_preset}, reference date {ref})")
#     ctx = dict(cache_dir=out / "_cache", raw_dir=out / "_cache_ocr", ocr_lock=threading.Lock(), ocr=make_ocr(False if args.no_gpu else None, kw),
#                min_conf=args.min_conf, keep_big=args.keep_big, ref=ref, base=base, key=key, model=args.model, fp=fp, ocr_fp=ocr_fp)

#     done, failed, spent, lock = [0], [], [0.0], threading.Lock()

#     def job(item):
#         try:
#             res = process_one(item, ctx)
#             u = res.get("usage") or {}
#             with lock:
#                 done[0] += 1
#                 spent[0] += ((u.get("prompt_tokens") or 0) * PRICE_IN + (u.get("completion_tokens") or 0) * PRICE_OUT) / 1e6
#                 print(f"[{done[0]:>4}/{len(todo)}] {item['name']}  {len(res['ocr'])}/{res.get('n_raw', '?')} boxes  tokens in/out {u.get('prompt_tokens')}/{u.get('completion_tokens')}"
#                       f"  spent ${spent[0]:.3f}", flush=True)
#         except Exception as e:
#             with lock:
#                 done[0] += 1
#                 failed.append((item["name"], repr(e)[:200]))
#                 print(f"[{done[0]:>4}/{len(todo)}] {item['name']}  FAILED {e!r}"[:300], flush=True)
#     if todo:
#         with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
#             list(ex.map(job, todo))

#     # ---- assemble (free: works from the cache)
#     kept, flagged, rows, tokens = [], [], [], [0, 0]
#     for it in items:
#         cp = cache_file(out / "_cache", it, fp)
#         if not cp.exists():
#             rows.append([it["name"], it["source"], "FAILED", "no cached answer (the call failed; run again)", ""])
#             continue
#         cached = json.loads(cp.read_text(encoding="utf-8"))
#         tokens[0] += (cached.get("usage") or {}).get("prompt_tokens") or 0
#         tokens[1] += (cached.get("usage") or {}).get("completion_tokens") or 0
#         rec, problems, notes = assemble(it, cached, ref, args.merge_gap)
#         status = "ok" if not problems else "flagged"
#         rows.append([it["name"], it["source"], status, " | ".join(problems), " | ".join(notes)[:1500]])
#         if rec is None:
#             continue
#         rec["review"]["problems"] = problems
#         (kept if (not problems or args.keep_flagged) else flagged).append((it, rec))

#     rng = random.Random(args.seed)
#     order = sorted(range(len(kept)), key=lambda i: kept[i][1]["image"])
#     rng.shuffle(order)
#     n = len(kept)
#     n_val, n_test = round(n * fr[1]), round(n * fr[2])
#     for rank, i in enumerate(order):
#         kept[i][1]["split"] = "val" if rank < n_val else "test" if rank < n_val + n_test else "train"
#     for _, rec in flagged:
#         rec["split"] = "train"
#     kept.sort(key=lambda x: x[1]["image"])

#     def dump(path, recs):
#         with open(path, "w", encoding="utf-8") as f:
#             for _, r in recs:
#                 f.write(json.dumps(r, ensure_ascii=False) + "\n")
#     dump(out / "annotations.jsonl", kept)
#     dump(out / "annotations_review.jsonl", flagged)
#     with open(out / "review.csv", "w", newline="", encoding="utf-8-sig") as f:
#         w = csv.writer(f)
#         w.writerow(["image", "source_file", "status", "problems", "notes"])
#         w.writerows(rows)

#     if args.preview:
#         (out / "preview").mkdir(exist_ok=True)
#         pool = kept + flagged
#         for it, rec in random.Random(args.seed).sample(pool, min(args.preview, len(pool))):
#             draw_preview(rec, it, out / "preview" / it["name"])

#     # ---- report
#     tag_counts = {t: sum(l["label"] == t for _, r in kept for l in r["lines"]) for t in TAGS}
#     splits = {s: sum(r["split"] == s for _, r in kept) for s in ("train", "val", "test")}
#     print("\n" + "=" * 70)
#     print(f"annotations.jsonl: {len(kept)} flyers  {splits}   |   {len(flagged)} flagged -> annotations_review.jsonl   |   {len(failed)} calls failed")
#     print("lines per tag:", tag_counts)
#     n_missed = sum(1 for r in rows if "OCR missed" in r[3])
#     if n_missed:
#         print(f"{n_missed} flyers were flagged because the OCR missed core text. Check them in preview/ (black rectangles) - if they are mostly the decorative "
#               "flyers, the kept set is biased towards plain fonts: try another --ocr-preset / OCR engine before you train.")
#     print(f"tokens in/out so far: {tokens[0]:,} / {tokens[1]:,}  (about ${(tokens[0] * PRICE_IN + tokens[1] * PRICE_OUT) / 1e6:.2f} at ${PRICE_IN}/${PRICE_OUT} per 1M)")
#     reasons = {}
#     for r in rows:
#         for p in filter(None, r[3].split(" | ")):
#             k = re.sub(r"['\"].*|\d{4}-\d{2}-\d{2}|\d+", "#", p)[:60]
#             reasons[k] = reasons.get(k, 0) + 1
#     for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])[:8]:
#         print(f"   flagged because: {k}  x{v}")
#     if failed:
#         print("failed (run the same command again to retry only these):")
#         for nme, e in failed[:10]:
#             print("  ", nme, e)
#     print("Next: open preview/ and review.csv, then set DATA_PATH = ['./flyer_dataset', './%s'] in Flyer_Classification.py" % out.name)


# if __name__ == "__main__":
#     main()


'''
VER 1
'''

# #!/usr/bin/env python3
# """Turn a folder of scraped flyer images into a training set in the same format as your generated flyer_dataset
# (an images/ folder + annotations.jsonl), using an OCR engine for the text-line boxes and an LLM for the labels.

# WHY TWO TOOLS: your three models train on PIXEL-ACCURATE text-line boxes (quads). Language models cannot give boxes that
# precise, so the OCR engine (EasyOCR) finds the lines and their boxes, and the LLM (protected.gpt-5.6-luna) looks at the flyer
# plus the numbered OCR lines and (a) tags each line title / day / time / location / contact / description / other, fixing OCR
# misreads, and (b) reads the date, time and recurrence information (multi-day events, "Every Friday", ...).

# SETUP (PowerShell):
#     python -m pip install easyocr requests opencv-python numpy        (EasyOCR downloads its models on first use)
#     $env:TAMUS_AI_CHAT_API_KEY = "YOUR_API_KEY_HERE"
#     $env:TAMUS_AI_CHAT_API_ENDPOINT = "https://chat-api.tamu.ai"

# RUN:
#     1) smoke test on 5 flyers, then open flyer_real/preview/ and check that the coloured boxes and tags look right
#         python make_annotations.py --images scraped_flyers --out flyer_real --ref-date 2026-11-17 --limit 5 --preview 5
#     2) everything (safe to stop and re-run: finished flyers are cached in flyer_real/_cache and are not paid for twice)
#         python make_annotations.py --images scraped_flyers --out flyer_real --ref-date 2026-11-17 --workers 4 --preview 30

# OUTPUT in --out:
#     images/web_<id>.jpg          the flyers (EXIF rotation applied, longest side <= --max-side), ASCII file names
#     annotations.jsonl            the flyers that passed the automatic checks
#     annotations_review.jsonl     flyers that failed a check (see review.csv for why); excluded unless --keep-flagged
#     review.csv                   one row per flyer with its problems and notes
#     preview/                     pictures with the boxes and tags drawn on, for spot checks
#     _cache/                      raw OCR + LLM answers (re-building annotations.jsonl from them costs nothing)

# USE IT FOR TRAINING: in Flyer_Classification.py set
#     DATA_PATH = ['./flyer_dataset', './flyer_real']        (the loader takes a list of folders)
# """
# import argparse
# import base64
# import csv
# import difflib
# import hashlib
# import json
# import random
# import re
# import sys
# import threading
# import time
# from concurrent.futures import ThreadPoolExecutor
# from datetime import date, datetime
# from pathlib import Path

# import cv2
# import numpy as np
# import requests

# # ----------------------------------------------------------------------------------------------- settings
# MODEL = "protected.gpt-5.6-luna"
# PRICE_IN, PRICE_OUT = 0.20, 1.20                 # $ per 1M tokens (input, output) for the cost estimate
# OCR_LANGS = ["en"]
# MAX_BOXES = 150                                  # keep the 150 most confident OCR boxes of a flyer
# TAGS = ["title", "description", "location", "day", "time", "contact", "other"]      # same names as TAGS in Flyer_DataLoader.py
# CORE_TAGS = ("title", "day", "time", "location")
# IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
# TAG_COLORS = {"title": (0, 0, 255), "day": (0, 160, 0), "time": (200, 120, 0), "location": (200, 0, 200),
#               "contact": (0, 140, 255), "description": (160, 160, 0), "other": (130, 130, 130)}       # BGR, for the preview pictures

# PROMPT = """You are building training data for a system that reads event flyers.
# You get ONE flyer image and a numbered list of text boxes that an OCR engine found on it (id, the text it read, and where the box is:
# x/y of its centre and its height, as % of the image). The OCR text can contain mistakes.

# TASK A - for EVERY OCR box (every id from 0 to {N_LAST}, once each, in order) give its tag and its text.
# Text = exactly as PRINTED on the flyer (keep capitalisation, punctuation, symbols). Only correct OCR mistakes you can clearly see in the image.
# Never add words that are not in that box, never reword, never merge boxes.
# Tags:
#   title        the event's name / headline: every line of it, including a subtitle or tagline that belongs to the name.
#   day          anything that says WHEN by date: weekday, date, month, year, date ranges, and repetition phrases such as
#                "Every Friday", "Saturdays", "First Thursday of every month", "Weekly".
#   time         start / end / doors times ("7 PM", "6:30-8:30 PM", "Doors 6 | Show 7", "Noon").
#   location     where it happens: venue, room, street address, city / state / zip; for online events the platform and join link (Zoom, YouTube Live...).
#   contact      phone numbers, e-mail addresses, websites, social handles, RSVP / ticket / registration links, "contact Jane Doe".
#   description  other text about the event itself: what happens, who or what is featured, performers / speakers, agenda, price / admission,
#                age limits, food, dress code, "all welcome".
#   other        decoration and anything not about the event: bullets, dividers, logos, sponsor or organiser brand names, watermarks, photo credits,
#                stray symbols or fragments from artwork, text you cannot read.
# If ONE box mixes two kinds of text (e.g. "SAT OCT 10 | 7 PM"), split it into parts in reading order, each with its own tag and text.
# Almost every box is a single part.

# TASK B - read the flyer as a whole and fill "event". Use null / false / [] when the flyer does not say.
# DATE
#   first_date     YYYY-MM-DD of the first day. A printed year always wins. If no year is printed, use the reference date {REF}: take the earliest date
#                  on or after it; if a weekday is printed with the date, take the first such year in which that date really falls on that weekday.
#                  Add "year not printed" to "uncertain" when you had to choose.
#   printed_weekday  the weekday exactly as printed next to the date ("Sat", "Tuesday"), or null. Do NOT compute it.
#   kind           "single" one date | "range" ONE event over consecutive days ("Oct 10-12", "Fri-Sun, June 6-8", "Dec 30 - Jan 2")
#                  | "multiple" separate dates ("Oct 3, 10 and 17") | "recurring" it repeats | "none" no date printed.
#   end_date       range only: the LAST day (carry month / year across the boundary).
#   extra_dates    multiple only: the other printed dates (never invent any).
#   recurring      true if the flyer says the event repeats ("Every Friday", "Fridays", "weekly", "every other Tuesday", "first Thursday of every month", "daily", "Mon-Fri").
#   frequency      "daily" | "weekly" | "biweekly" | "monthly" | "yearly" | "other" (recurring only).  "Mon-Fri" = weekly with weekdays Monday..Friday.
#   weekdays       full English names of the weekdays it repeats on, if stated.   ordinals: "first" | "second" | "third" | "fourth" | "last" if stated.
#   until          the last date of the series if printed, else null.
#   For a recurring event first_date stays null unless the flyer prints a start date ("starting Oct 3"). NEVER make a date up from a weekday alone.
# TIME (24-hour HH:MM)
#   start_24h      when the event STARTS (the show / start time), NOT the doors time. If only a doors time is printed, start_24h is null.
#   end_24h        only if an end time is printed ("until late" -> null). Do not guess.      doors_24h: the doors / check-in time if printed.
#   "7-9 PM" -> 19:00 and 21:00 (the PM applies to both). Noon = 12:00, midnight = 00:00.
#   Several start times ("2 PM & 7 PM"): earliest in start_24h, the rest in extra_starts.      "All day": all_day true, times null.
#   If AM/PM is not printed choose the most plausible and add "am/pm assumed" to "uncertain".
# virtual          true only if the event is online-only.
# is_event_flyer   false if the image is not an announcement of an event.
# missed_text      text that is clearly readable on the flyer but not inside ANY OCR box: [{"tag": ..., "text": ...}], else [].

# Return ONLY this JSON object (no markdown, no commentary):
# {
#   "is_event_flyer": true,
#   "lines": [ {"id": 0, "parts": [ {"tag": "title", "text": "..."} ]}, ... ],
#   "missed_text": [],
#   "event": {
#     "date": {"first_date": null, "end_date": null, "printed_weekday": null, "kind": "none", "extra_dates": [],
#              "recurring": false, "frequency": null, "weekdays": [], "ordinals": [], "until": null},
#     "time": {"start_24h": null, "end_24h": null, "doors_24h": null, "extra_starts": [], "all_day": false},
#     "virtual": false
#   },
#   "uncertain": []
# }

# OCR boxes:
# {OCR_LINES}"""


# # ----------------------------------------------------------------------------------------------- geometry (exact copies of the helpers in Flyer_DataLoader.py)
# def _rect(c, u, v, w, h):
#     # rectangle with centre c, text direction u (unit), perpendicular v, width w, height h -> (tl, tr, br, bl)
#     return np.array([c - u * w / 2 - v * h / 2, c + u * w / 2 - v * h / 2, c + u * w / 2 + v * h / 2, c - u * w / 2 + v * h / 2], np.float32)


# def canonical_from_box(box):
#     # a rotated rectangle (4 points, any order) -> quad in reading direction
#     box = np.asarray(box, np.float32)
#     c = box.mean(0)
#     e1, e2 = box[1] - box[0], box[2] - box[1]
#     l1, l2 = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
#     if max(l1, l2) / max(min(l1, l2), 1e-6) >= 1.25:          # clearly longer one way: that is the text direction
#         u_vec, h = (e1, l2) if l1 >= l2 else (e2, l1)
#     else:                                                      # roughly square (a single letter): assume upright
#         u_vec, h = (e1, l2) if abs(e1[0]) >= abs(e2[0]) else (e2, l1)
#     w = float(np.linalg.norm(u_vec))
#     u = u_vec / max(w, 1e-6)
#     if u[0] < 0:
#         u = -u
#     v = np.array([-u[1], u[0]], np.float32)
#     return _rect(c, u, v, w, h)


# def slice_quad(q, f0, f1):
#     """the piece of a quad between fractions f0 and f1 of its length"""
#     q = np.asarray(q, float)
#     top = lambda t: q[0] + (q[1] - q[0]) * t
#     bot = lambda t: q[3] + (q[2] - q[3]) * t
#     return np.array([top(f0), top(f1), bot(f1), bot(f0)])


# def bbox_of(quads):
#     pts = np.concatenate([np.asarray(q, float).reshape(-1, 2) for q in quads])
#     x0, y0 = pts.min(0)
#     x1, y1 = pts.max(0)
#     return [int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))]


# def reading_order(lines):
#     """top to bottom, left to right inside a row"""
#     rows = []
#     for l in sorted(lines, key=lambda l: (l["bbox"][1] + l["bbox"][3]) / 2):
#         cy, h = (l["bbox"][1] + l["bbox"][3]) / 2, l["bbox"][3] - l["bbox"][1]
#         if rows and abs(cy - rows[-1]["cy"]) < 0.5 * max(h, rows[-1]["h"]):
#             rows[-1]["items"].append(l)
#         else:
#             rows.append(dict(cy=cy, h=h, items=[l]))
#     return [l for r in rows for l in sorted(r["items"], key=lambda l: l["bbox"][0])]


# # ----------------------------------------------------------------------------------------------- images + OCR
# def read_image(path):
#     data = np.fromfile(str(path), np.uint8)             # imdecode(fromfile) also works with non-ASCII Windows paths
#     return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


# def prepare_images(src_dir, out_dir, max_side):
#     """copies every readable, non-duplicate flyer to out/images/web_<hash>.jpg -> list of dicts"""
#     img_dir = Path(out_dir) / "images"
#     img_dir.mkdir(parents=True, exist_ok=True)
#     items, seen, skipped = [], set(), []
#     for p in sorted(q for q in Path(src_dir).rglob("*") if q.suffix.lower() in IMAGE_EXTS):
#         raw = np.fromfile(str(p), np.uint8)
#         key = hashlib.sha1(raw.tobytes()).hexdigest()[:10]
#         if key in seen:
#             skipped.append(f"{p.name}: duplicate")
#             continue
#         seen.add(key)
#         name, dst = f"web_{key}.jpg", img_dir / f"web_{key}.jpg"
#         img = read_image(dst) if dst.exists() else cv2.imdecode(raw, cv2.IMREAD_COLOR)
#         if img is None:
#             skipped.append(f"{p.name}: cannot be read")
#             continue
#         if not dst.exists():
#             h, w = img.shape[:2]
#             s = max_side / max(h, w)
#             if s < 1:
#                 img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
#             cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(dst))
#         items.append(dict(name=name, path=str(dst), w=img.shape[1], h=img.shape[0], source=p.name))
#     for s in skipped:
#         print("  skipped", s)
#     return items


# def make_ocr(gpu=None):
#     """-> function(image_path) -> [{"box": 4 corner points, "text": str, "conf": float}]   (swap this out to use another OCR engine)"""
#     try:
#         import easyocr
#     except ImportError:
#         sys.exit("EasyOCR is not installed:  python -m pip install easyocr")
#     if gpu is None:
#         try:
#             import torch
#             gpu = torch.cuda.is_available()
#         except Exception:
#             gpu = False
#     reader = easyocr.Reader(OCR_LANGS, gpu=gpu)

#     def run(path):
#         out = []
#         for box, text, conf in reader.readtext(str(path)):
#             text = (text or "").strip()
#             if text:
#                 out.append(dict(box=[[float(x), float(y)] for x, y in box], text=text, conf=float(conf)))
#         return out
#     return run


# # ----------------------------------------------------------------------------------------------- the LLM call
# _state = dict(temperature=0)


# def api_cfg():
#     import os
#     key = os.environ.get("TAMUS_AI_CHAT_API_KEY")
#     if not key:
#         sys.exit('Set TAMUS_AI_CHAT_API_KEY first ($env:TAMUS_AI_CHAT_API_KEY = "..." in PowerShell).')
#     return key, os.environ.get("TAMUS_AI_CHAT_API_ENDPOINT", "https://chat-api.tamu.ai").rstrip("/")


# def _extract_json(text):
#     text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
#     try:
#         return json.loads(text)
#     except json.JSONDecodeError:
#         m = re.search(r"\{.*\}", text, re.S)
#         if not m:
#             raise
#         return json.loads(m.group(0))


# def ask_llm(base, key, model, prompt, image_path):
#     """-> (parsed JSON, usage). Retries rate limits and unparsable answers; drops 'temperature' for models that refuse it."""
#     mime = "image/jpeg"
#     url = f"data:{mime};base64," + base64.b64encode(Path(image_path).read_bytes()).decode()
#     headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
#     attempt = 0
#     while True:
#         body = {"model": model, "stream": False,
#                 "messages": [{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": url}}]}]}
#         if _state["temperature"] is not None:
#             body["temperature"] = _state["temperature"]
#         r = requests.post(f"{base}/api/chat/completions", headers=headers, json=body, timeout=400)
#         if r.status_code == 400 and "temperature" in body and "temperature" in r.text.lower():
#             _state["temperature"] = None
#             continue
#         if r.status_code in (429, 500, 502, 503, 504) and attempt < 4:
#             attempt += 1
#             time.sleep(2 ** attempt)
#             continue
#         if not r.ok:
#             raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
#         j = r.json()
#         content = j["choices"][0]["message"]["content"]
#         if isinstance(content, list):
#             content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
#         usage = j.get("usage") or {}
#         try:
#             return _extract_json(content or ""), usage
#         except json.JSONDecodeError:
#             attempt += 1
#             if attempt > 2:
#                 raise RuntimeError("the model did not return valid JSON: " + (content or "")[:200])


# def ocr_list(boxes, W, H):
#     rows = []
#     for i, b in enumerate(boxes):
#         pts = np.array(b["box"])
#         x0, y0 = pts.min(0)
#         x1, y1 = pts.max(0)
#         rows.append(f"[{i}] {json.dumps(b['text'], ensure_ascii=False)}   (centre x={100 * (x0 + x1) / 2 / W:.0f}%, y={100 * (y0 + y1) / 2 / H:.0f}%, "
#                     f"height={100 * (y1 - y0) / H:.1f}%)")
#     return "\n".join(rows)


# def process_one(item, ctx):
#     """OCR + LLM for one flyer, cached in _cache/<name>.json. Returns the cache dict (or None if it failed)"""
#     cache = ctx["cache_dir"] / (item["name"] + ".json")
#     if cache.exists():
#         return json.loads(cache.read_text(encoding="utf-8"))
#     with ctx["ocr_lock"]:
#         boxes = ctx["ocr"](item["path"])
#     boxes = [b for b in boxes if b["conf"] >= ctx["min_conf"]]
#     if len(boxes) > MAX_BOXES:
#         keep = sorted(sorted(range(len(boxes)), key=lambda i: -boxes[i]["conf"])[:MAX_BOXES])
#         boxes = [boxes[i] for i in keep]
#     llm, usage = None, {}
#     if boxes:
#         prompt = PROMPT.replace("{N_LAST}", str(len(boxes) - 1)).replace("{REF}", ctx["ref"]).replace("{OCR_LINES}", ocr_list(boxes, item["w"], item["h"]))
#         llm, usage = ask_llm(ctx["base"], ctx["key"], ctx["model"], prompt, item["path"])
#     result = dict(ocr=boxes, llm=llm, usage=dict(prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens")), model=ctx["model"])
#     cache.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
#     return result


# # ----------------------------------------------------------------------------------------------- turning the answers into one annotation record
# def valid_iso(s):
#     if isinstance(s, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", s.strip()):
#         try:
#             return datetime.strptime(s.strip(), "%Y-%m-%d").date()
#         except ValueError:
#             return None
#     return None


# def valid_hhmm(s):
#     m = re.fullmatch(r"\s*([01]?\d|2[0-3]):([0-5]\d)\s*", s) if isinstance(s, str) else None
#     return f"{int(m.group(1)):02d}:{m.group(2)}" if m else None


# def words_of(text, quad, label, group):
#     out = []
#     n = max(len(text), 1)
#     for m in re.finditer(r"\S+", text):
#         q = slice_quad(quad, m.start() / n, m.end() / n)
#         out.append(dict(text=m.group(0), label=label, quad=np.round(q, 1).tolist(), bbox=bbox_of([q]), curved=False, line_group=group))
#     return out


# def build_event(llm, problems, notes):
#     ev = llm.get("event") if isinstance(llm.get("event"), dict) else {}
#     d, t = (ev.get("date") or {}), (ev.get("time") or {})
#     day = {}
#     first, end = valid_iso(d.get("first_date")), valid_iso(d.get("end_date"))
#     kind = d.get("kind") if d.get("kind") in ("single", "range", "multiple", "recurring", "none") else "none"
#     if d.get("first_date") and not first:
#         problems.append(f"first_date {d.get('first_date')!r} is not a valid date")
#     if first:
#         day.update(iso=first.isoformat(), weekday=first.strftime("%A"), month=first.strftime("%B"), day=first.day, year=first.year)
#         pw = d.get("printed_weekday")
#         if isinstance(pw, str) and kind in ("single", "range", "multiple") and pw.strip()[:3].lower() != first.strftime("%a").lower():
#             problems.append(f"flyer prints weekday {pw!r} but {first.isoformat()} is a {first.strftime('%A')}")
#     if end and first and end > first:
#         day["end_iso"] = end.isoformat()
#     elif d.get("end_date"):
#         problems.append(f"end_date {d.get('end_date')!r} is not after first_date")
#     extra = [x.isoformat() for x in map(valid_iso, d.get("extra_dates") or []) if x]
#     if extra:
#         day["extra_dates"] = extra
#     if d.get("recurring"):
#         day["recurring"] = True
#         wds = [w for w in (d.get("weekdays") or []) if isinstance(w, str)]
#         if "weekday" not in day and wds:
#             day["weekday"] = wds[0]
#         for k in ("frequency", "ordinals"):
#             if d.get(k):
#                 day[k] = d[k]
#         if wds:
#             day["weekdays"] = wds
#         if valid_iso(d.get("until")):
#             day["until"] = d["until"]
#         kind = "recurring"
#     day["kind"] = kind
#     tm = {}
#     for k in ("start_24h", "end_24h", "doors_24h"):
#         if t.get(k) and not valid_hhmm(t.get(k)):
#             problems.append(f"{k} {t.get(k)!r} is not HH:MM")
#         if valid_hhmm(t.get(k)):
#             tm[k] = valid_hhmm(t[k])
#     xs = [valid_hhmm(x) for x in (t.get("extra_starts") or [])]
#     if any(xs):
#         tm["extra_starts"] = [x for x in xs if x]
#     if t.get("all_day"):
#         tm["all_day"] = True
#     loc = {"kind": "virtual"} if ev.get("virtual") else {}
#     notes.extend(str(x) for x in (llm.get("uncertain") or []))
#     return day, tm, loc


# def assemble(item, cached, ref):
#     """-> (record or None, problems, notes)"""
#     ocr, llm = cached.get("ocr") or [], cached.get("llm")
#     problems, notes = [], []
#     if not ocr:
#         return None, ["the OCR found no text"], notes
#     if not isinstance(llm, dict):
#         return None, ["no usable answer from the model"], notes
#     if llm.get("is_event_flyer") is False:
#         problems.append("the model says this is not an event flyer")
#     answers = {it["id"]: it for it in (llm.get("lines") or []) if isinstance(it, dict) and isinstance(it.get("id"), int)}
#     W, H = item["w"], item["h"]
#     lines, missing, changed = [], 0, 0
#     for i, ob in enumerate(ocr):
#         quad = canonical_from_box(ob["box"])
#         quad[:, 0], quad[:, 1] = np.clip(quad[:, 0], 0, W), np.clip(quad[:, 1], 0, H)
#         it, parts = answers.get(i), []
#         for p in (it or {}).get("parts") or []:
#             if isinstance(p, dict) and str(p.get("text") or "").strip():
#                 tag = p.get("tag") if p.get("tag") in TAGS else "other"
#                 parts.append((tag, str(p["text"]).strip()))
#         if not parts:
#             missing += 1
#             parts = [("other", ob["text"])]
#         joined = " ".join(t for _, t in parts)
#         if difflib.SequenceMatcher(None, ob["text"].casefold(), joined.casefold()).ratio() < 0.6:
#             changed += 1
#             notes.append(f"box {i}: OCR read {ob['text']!r}, model says {joined!r}")
#         if len(parts) == 1:
#             spans = [(0.0, 1.0)]
#         else:                                                  # one OCR box holds several kinds of text: cut the quad in proportion to the characters
#             total, pos, spans = sum(len(t) for _, t in parts) + len(parts) - 1, 0, []
#             for _, t in parts:
#                 spans.append((pos / total, (pos + len(t)) / total))
#                 pos += len(t) + 1
#         for (tag, text), (f0, f1) in zip(parts, spans):
#             q = slice_quad(quad, f0, f1)
#             lines.append(dict(text=text, label=tag, quad=np.round(q, 1).tolist(), bbox=bbox_of([q]), curved=False,
#                               ocr_text=ob["text"], ocr_conf=round(ob["conf"], 3), split_estimated=len(parts) > 1))
#     if missing > 0.25 * len(ocr):
#         problems.append(f"the model's answer skipped {missing} of {len(ocr)} OCR boxes")
#     if changed > 0.3 * len(ocr):
#         problems.append(f"model text differs a lot from the OCR text on {changed} of {len(ocr)} boxes (OCR may be poor on this flyer)")
#     for m in llm.get("missed_text") or []:
#         if isinstance(m, dict) and m.get("text"):
#             (problems if m.get("tag") in CORE_TAGS else notes).append(f"OCR missed {m.get('tag')}: {m.get('text')!r}")
#     if not any(l["label"] == "title" for l in lines):
#         problems.append("no line was tagged title")
#     day_norm, time_norm, loc_norm = build_event(llm, problems, notes)
#     if not any(l["label"] == "day" for l in lines) and not day_norm.get("recurring"):
#         notes.append("no date line found")
#     lines = reading_order(lines)
#     words = []
#     for k, l in enumerate(lines, 1):
#         l["id"] = l["group"] = k
#         words += words_of(l["text"], l["quad"], l["label"], k)
#     fields = {}
#     for tag in ("title", "description", "location", "day", "time", "contact"):
#         ls = [l for l in lines if l["label"] == tag]
#         fields[tag] = dict(text=" ".join(l["text"] for l in ls), bbox=bbox_of([l["quad"] for l in ls]) if ls else None,
#                            lines=[dict(text=l["text"], bbox=l["bbox"], quad=l["quad"], curved=False) for l in ls])
#     fields["day"]["normalized"], fields["time"]["normalized"], fields["location"]["normalized"] = day_norm, time_norm, loc_norm
#     rec = dict(image="images/" + item["name"], width=W, height=H, source="web", source_file=item["source"], ref_date=ref,
#                has_description=bool(fields["description"]["text"]), fields=fields, contact_text=fields["contact"]["text"],
#                words=words, lines=lines, review=dict(notes=notes))
#     return rec, problems, notes


# # ----------------------------------------------------------------------------------------------- previews
# def draw_preview(rec, item, path):
#     img = read_image(item["path"])
#     for l in rec["lines"]:
#         pts = np.round(np.array(l["quad"])).astype(np.int32)
#         col = TAG_COLORS.get(l["label"], (0, 0, 0))
#         cv2.polylines(img, [pts], True, col, 2)
#         label = f"{l['id']} {l['label']}"
#         (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
#         x, y = int(pts[:, 0].min()), int(pts[:, 1].min())
#         cv2.rectangle(img, (x, max(y - th - 6, 0)), (x + tw + 4, max(y - 1, th + 5)), col, -1)
#         cv2.putText(img, label, (x + 2, max(y - 4, th + 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
#     cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tofile(str(path))


# # ----------------------------------------------------------------------------------------------- main
# def main():
#     ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
#     ap.add_argument("--images", required=True, help="folder with the scraped flyers (sub-folders are searched too)")
#     ap.add_argument("--out", default="flyer_real", help="output dataset folder")
#     ap.add_argument("--ref-date", default=date.today().isoformat(), help="what 'today' is for flyers that print no year (YYYY-MM-DD)")
#     ap.add_argument("--model", default=MODEL)
#     ap.add_argument("--limit", type=int, help="only the first N flyers (smoke test)")
#     ap.add_argument("--workers", type=int, default=1, help="flyers in flight at once (OCR itself runs one at a time)")
#     ap.add_argument("--max-side", type=int, default=2000, help="shrink flyers whose longest side is bigger than this")
#     ap.add_argument("--min-conf", type=float, default=0.10, help="drop OCR boxes with less confidence than this")
#     ap.add_argument("--split", default="0.8,0.1,0.1", help="train,val,test fractions")
#     ap.add_argument("--seed", type=int, default=1)
#     ap.add_argument("--keep-flagged", action="store_true", help="put flyers that failed a check into annotations.jsonl anyway")
#     ap.add_argument("--preview", type=int, default=0, help="draw boxes + tags on N random flyers into preview/")
#     ap.add_argument("--no-gpu", action="store_true")
#     args = ap.parse_args()

#     ref = date.fromisoformat(args.ref_date).isoformat()
#     fr = [float(x) for x in args.split.split(",")]
#     if len(fr) != 3 or abs(sum(fr) - 1) > 1e-6:
#         sys.exit("--split must be three fractions that add up to 1, e.g. 0.8,0.1,0.1")
#     out = Path(args.out)
#     (out / "_cache").mkdir(parents=True, exist_ok=True)
#     print(f"Preparing images from {args.images} ...")
#     items = prepare_images(args.images, out, args.max_side)
#     if args.limit:
#         items = items[:args.limit]
#     if not items:
#         sys.exit("No readable images found.")
#     key, base = api_cfg()
#     todo = [it for it in items if not (out / "_cache" / (it["name"] + ".json")).exists()]
#     print(f"{len(items)} flyers, {len(items) - len(todo)} already cached, {len(todo)} to do (model {args.model}, reference date {ref})")
#     ctx = dict(cache_dir=out / "_cache", ocr_lock=threading.Lock(), ocr=make_ocr(False if args.no_gpu else None) if todo else None,
#                min_conf=args.min_conf, ref=ref, base=base, key=key, model=args.model)

#     done, failed, spent, lock = [0], [], [0.0], threading.Lock()

#     def job(item):
#         try:
#             res = process_one(item, ctx)
#             u = res.get("usage") or {}
#             with lock:
#                 done[0] += 1
#                 spent[0] += ((u.get("prompt_tokens") or 0) * PRICE_IN + (u.get("completion_tokens") or 0) * PRICE_OUT) / 1e6
#                 print(f"[{done[0]:>4}/{len(todo)}] {item['name']}  {len(res['ocr'])} boxes  tokens in/out {u.get('prompt_tokens')}/{u.get('completion_tokens')}"
#                       f"  spent ${spent[0]:.3f}", flush=True)
#         except Exception as e:
#             with lock:
#                 done[0] += 1
#                 failed.append((item["name"], repr(e)[:200]))
#                 print(f"[{done[0]:>4}/{len(todo)}] {item['name']}  FAILED {e!r}"[:300], flush=True)
#     if todo:
#         with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
#             list(ex.map(job, todo))

#     # ---- assemble (free: works from the cache)
#     kept, flagged, rows, tokens = [], [], [], [0, 0]
#     for it in items:
#         cp = out / "_cache" / (it["name"] + ".json")
#         if not cp.exists():
#             rows.append([it["name"], it["source"], "FAILED", "no cached answer (the call failed; run again)", ""])
#             continue
#         cached = json.loads(cp.read_text(encoding="utf-8"))
#         tokens[0] += (cached.get("usage") or {}).get("prompt_tokens") or 0
#         tokens[1] += (cached.get("usage") or {}).get("completion_tokens") or 0
#         rec, problems, notes = assemble(it, cached, ref)
#         status = "ok" if not problems else "flagged"
#         rows.append([it["name"], it["source"], status, " | ".join(problems), " | ".join(notes)[:1500]])
#         if rec is None:
#             continue
#         rec["review"]["problems"] = problems
#         (kept if (not problems or args.keep_flagged) else flagged).append((it, rec))

#     rng = random.Random(args.seed)
#     order = sorted(range(len(kept)), key=lambda i: kept[i][1]["image"])
#     rng.shuffle(order)
#     n = len(kept)
#     n_val, n_test = round(n * fr[1]), round(n * fr[2])
#     for rank, i in enumerate(order):
#         kept[i][1]["split"] = "val" if rank < n_val else "test" if rank < n_val + n_test else "train"
#     for _, rec in flagged:
#         rec["split"] = "train"
#     kept.sort(key=lambda x: x[1]["image"])

#     def dump(path, recs):
#         with open(path, "w", encoding="utf-8") as f:
#             for _, r in recs:
#                 f.write(json.dumps(r, ensure_ascii=False) + "\n")
#     dump(out / "annotations.jsonl", kept)
#     dump(out / "annotations_review.jsonl", flagged)
#     with open(out / "review.csv", "w", newline="", encoding="utf-8-sig") as f:
#         w = csv.writer(f)
#         w.writerow(["image", "source_file", "status", "problems", "notes"])
#         w.writerows(rows)

#     if args.preview:
#         (out / "preview").mkdir(exist_ok=True)
#         pool = kept + flagged
#         for it, rec in random.Random(args.seed).sample(pool, min(args.preview, len(pool))):
#             draw_preview(rec, it, out / "preview" / it["name"])

#     # ---- report
#     tag_counts = {t: sum(l["label"] == t for _, r in kept for l in r["lines"]) for t in TAGS}
#     splits = {s: sum(r["split"] == s for _, r in kept) for s in ("train", "val", "test")}
#     print("\n" + "=" * 70)
#     print(f"annotations.jsonl: {len(kept)} flyers  {splits}   |   {len(flagged)} flagged -> annotations_review.jsonl   |   {len(failed)} calls failed")
#     print("lines per tag:", tag_counts)
#     print(f"tokens in/out so far: {tokens[0]:,} / {tokens[1]:,}  (about ${(tokens[0] * PRICE_IN + tokens[1] * PRICE_OUT) / 1e6:.2f} at ${PRICE_IN}/${PRICE_OUT} per 1M)")
#     reasons = {}
#     for r in rows:
#         for p in filter(None, r[3].split(" | ")):
#             k = re.sub(r"['\"].*|\d{4}-\d{2}-\d{2}|\d+", "#", p)[:60]
#             reasons[k] = reasons.get(k, 0) + 1
#     for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])[:8]:
#         print(f"   flagged because: {k}  x{v}")
#     if failed:
#         print("failed (run the same command again to retry only these):")
#         for nme, e in failed[:10]:
#             print("  ", nme, e)
#     print("Next: open preview/ and review.csv, then set DATA_PATH = ['./flyer_dataset', './%s'] in Flyer_Classification.py" % out.name)


# if __name__ == "__main__":
#     main()
