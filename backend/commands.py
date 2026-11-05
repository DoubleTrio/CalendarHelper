import io
import warnings

from fastapi import HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from context import EventContext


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


async def handle_image(image: UploadFile, context: EventContext) -> dict:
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
        return {"status": "received", "bytes": len(data), **details}
    finally:
        await image.close()


# TODO: LLM handles text
async def handle_text(text: str, context: EventContext):
    print("[CLIPCAL] Text:", text, flush=True)
    print("[CLIPCAL] Reference time:", context.referenceTime.isoformat(), flush=True)
    print("[CLIPCAL] Timezone:", context.timeZone, flush=True)
