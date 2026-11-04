import io
import warnings

from fastapi import FastAPI, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, field_validator

app = FastAPI(title="ClipCal Backend")

# Firefox extension origins use a per-install UUID, not the manifest's add-on ID.
# Example: moz-extension://11111111-2222-4333-8444-555555555555
# Answer the browser's OPTIONS preflight before it sends POST /text.
# This local-development rule allows Firefox extensions, not arbitrary web pages.
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"moz-extension://[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
    allow_methods=["POST"],
    allow_headers=["Content-Type"],
    allow_credentials=False,
)


# GET http://127.0.0.1:8000/ returns JSON. No API key is needed.
@app.get("/")
async def hello_world() -> dict[str, str]:
    return {"message": "Hello World"}





class TextRequest(BaseModel):
    # Signifies that no extra fields can be added.
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=20000)

    @field_validator("text")
    @classmethod
    def require_nonblank_text(cls, text: str) -> str:
        if not text.strip():
            raise ValueError("Selected text must not be blank")
        return text


@app.post("/text")
async def receive_text(request: TextRequest) -> dict[str, str]:
    # Development placeholder: print exactly what was selected, then acknowledge.
    # No LLM or Google Calendar request runs on the backend yet.
    print("[CalendarHelper] Text:", request.text, flush=True)
    return {"status": "received"}


MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 20_000_000


def inspect_image(data: bytes) -> dict:
    """Trust decoded bytes, not a file extension or client-supplied MIME type."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                if image.format not in {"PNG", "JPEG", "WEBP"}:
                    raise HTTPException(415, "Use a PNG, JPEG, or WebP image.")
                if getattr(image, "is_animated", False) or getattr(image, "n_frames", 1) > 1:
                    raise HTTPException(415, "Animated images are not supported. Use a single-frame PNG, JPEG, or WebP.")
                if image.width * image.height > MAX_IMAGE_PIXELS:
                    raise HTTPException(413, "Image must contain at most 20 million pixels.")
                details = {"format": image.format, "width": image.width, "height": image.height}
                image.verify()
            # Also force a decode: headers alone do not prove a usable image.
            with Image.open(io.BytesIO(data)) as image:
                image.load()
        return details
    except HTTPException:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise HTTPException(413, "Image dimensions are too large.")
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        raise HTTPException(415, "The uploaded file is not a valid supported image.")


@app.post("/image")
async def receive_image(image: UploadFile) -> dict:
    try:
        # Read one byte beyond the limit so oversized files can be rejected.
        data = await image.read(MAX_IMAGE_BYTES + 1)
        if len(data) > MAX_IMAGE_BYTES:
            raise HTTPException(413, "Image must be no larger than 10 MB.")
        if not data:
            raise HTTPException(400, "Image is empty.")
        details = await run_in_threadpool(inspect_image, data)
        print("[CalendarHelper] Image received:", details, "bytes:", len(data), flush=True)
        # Development placeholder: don't persist attachments or call an LLM yet.
        return {"status": "received", "bytes": len(data), **details}
    finally:
        await image.close()
