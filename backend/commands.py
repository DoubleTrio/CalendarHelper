import io
import logging
import os
import warnings

import requests
from fastapi import HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from context import EventContext
from flyer_service import extract_event
from scheduling import DEFAULT_MODEL, schedule


MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000

# Look to make sure is an image
def inspect_image(data: bytes) -> dict:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                if image.format not in {"PNG", "JPEG", "WEBP", "GIF"}:
                    raise HTTPException(415, "Use a PNG, JPEG, WebP, or GIF image.")
                if image.width * image.height > MAX_IMAGE_PIXELS:
                    raise HTTPException(413, "Image must contain at most 20 million pixels.")
                details = {"format": image.format, "width": image.width, "height": image.height}
                image.verify()
            with Image.open(io.BytesIO(data)) as image:
                image.load()
        return details
    except HTTPException:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise HTTPException(413, "Image dimensions are too large.")
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        raise HTTPException(415, "The uploaded file is not a valid supported image.")


async def handle_image(image: UploadFile, context: EventContext, extractor=None) -> dict:
    try:
        data = await image.read(MAX_IMAGE_BYTES + 1)
        if len(data) > MAX_IMAGE_BYTES:
            raise HTTPException(413, "Image must be no larger than 10 MB.")
        if not data:
            raise HTTPException(400, "Image is empty.")
        details = await run_in_threadpool(inspect_image, data)
        print(
            "[ClipCal] Image received:", details, "bytes:", len(data),
            "reference time:", context.referenceTime.isoformat(),
            "timezone:", context.timeZone, flush=True,
        )
        response = {"status": "received", "bytes": len(data), **details}
        if extractor is not None:
            # the flyer models are slow and blocking: keep them off the event loop
            try:
                response["event"] = await run_in_threadpool(extract_event, extractor, data, context)
                print("[ClipCal] Event:", response["event"], flush=True)      # debug: remove before deployment (logs flyer contents)
            except Exception:
                logging.getLogger("clipcal").exception("Flyer extraction failed")
                raise HTTPException(500, "Could not read the flyer image.")
        return response
    finally:
        await image.close()


async def handle_text(text: str, context: EventContext) -> dict:
    # requests is synchronous; keep the network call off FastAPI's event loop.
    try:
        result = await run_in_threadpool(
            schedule, text, context, os.environ.get("TAMUS_AI_CHAT_MODEL", DEFAULT_MODEL)
        )
        return result["expected"]
    except requests.Timeout as error:
        raise HTTPException(504, "Scheduling service timed out") from error
    except (requests.RequestException, RuntimeError, ValueError, KeyError, IndexError, TypeError) as error:
        # Do not expose provider response bodies or credentials to the frontend.
        raise HTTPException(502, "Could not generate a valid schedule") from error
