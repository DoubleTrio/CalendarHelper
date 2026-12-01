"""Bridge between the FastAPI backend and the flyer models (Flyer_*.py).

Folder layout this expects (next to main.py):
    flyer_model/Flyer_Classification.py, Flyer_DataLoader.py, Flyer_Net.py, Flyer_Calendar.py
    flyer_model/results/det.pt, ocr.pt, tagger.pt, charset.json        (the trained models)
Override with the environment variables FLYER_MODEL_DIR / FLYER_RESULTS_DIR.
"""
import io
import os
import sys
import threading
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image, ImageOps

MODEL_DIR = Path(os.environ.get("FLYER_MODEL_DIR", Path(__file__).resolve().parent / "flyer_model"))
RESULTS_DIR = Path(os.environ.get("FLYER_RESULTS_DIR", MODEL_DIR / "results"))
if str(MODEL_DIR) not in sys.path:               # the Flyer_*.py files import each other by plain module name
    sys.path.insert(0, str(MODEL_DIR))

from Flyer_Calendar import normalize_calendar    # noqa: E402  (pure Python, no torch)

_MODEL_FILES = ("det.pt", "ocr.pt", "tagger.pt", "charset.json")
_LOCK = threading.Lock()                          # one flyer through the models at a time


def load_extractor():
    """Load the three trained models. Slow (imports torch, reads the weights): call ONCE at server start-up."""
    missing = [n for n in _MODEL_FILES if not (RESULTS_DIR / n).exists()]
    if missing:
        raise RuntimeError("Flyer models not found: %s missing in %s (set FLYER_RESULTS_DIR, or CLIPCAL_SKIP_MODEL=1 to run without them)"
                           % (", ".join(missing), RESULTS_DIR))
    from Flyer_Classification import FlyerExtractor
    return FlyerExtractor(str(RESULTS_DIR))


def decode_rgb(data):
    """image bytes (PNG/JPEG/WebP, already validated) -> RGB uint8 array. Applies the phone-camera rotation flag and
    puts transparent pixels on white, so the models see what a person sees."""
    with Image.open(io.BytesIO(data)) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
            im = im.convert("RGBA")
            page = Image.new("RGBA", im.size, (255, 255, 255, 255))
            page.alpha_composite(im)
            im = page
        return np.array(im.convert("RGB"))


def reference_date(context):
    """'today' in the USER's time zone (the server's clock and time zone are irrelevant)"""
    return context.referenceTime.astimezone(ZoneInfo(context.timeZone)).date()


def result_to_event(result, context):
    """raw extractor output -> the JSON the extension gets (same shape as extraction_to_dict in Flyer_Classification.py)"""
    return dict(title=result["title"], date=result["date"], time=result["time"], location=result["location"],
                description=result["description"], recurrence=dict(result["recurrence"]),
                calendar=normalize_calendar(result["date"], result["time"], result["recurrence"], ref=reference_date(context)),
                timeZone=context.timeZone)


def extract_event(extractor, data, context):
    """image bytes + EventContext -> event dict. Blocking (runs the networks): call it with run_in_threadpool."""
    img = decode_rgb(data)
    with _LOCK:
        result = extractor(img)
    return result_to_event(result, context)
