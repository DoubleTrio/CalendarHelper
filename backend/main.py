import os
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from context import EventContext, image_context
from models import SchedulingResult, TextRequest
from commands import handle_image, handle_text
import flyer_service

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the three flyer models ONCE when the server starts (not per request).
    # CLIPCAL_SKIP_MODEL=1 starts the server without them (used by the tests).
    app.state.extractor = None if os.environ.get("CLIPCAL_SKIP_MODEL") == "1" else flyer_service.load_extractor()
    yield


# TODO: Add authentication before deployment.
app = FastAPI(title="ClipCal Backend", lifespan=lifespan)

TEXT_REQUEST_RATE = "10/minute"
limiter = Limiter(key_func=get_remote_address, storage_uri="memory://")
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Firefox extension origins use a per-install UUID, not the manifest's add-on ID.
# Example: moz-extension://11111111-2222-4333-8444-555555555555
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"moz-extension://[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
    allow_methods=["POST"],
    allow_headers=["Content-Type"],
    allow_credentials=False,
)


@app.post("/text", response_model=SchedulingResult, response_model_exclude_none=True)
@limiter.limit(TEXT_REQUEST_RATE)
async def receive_text(request: Request, payload: TextRequest) -> dict:
    return await handle_text(payload.text, payload)


@app.post("/image")
async def receive_image(
    request: Request,
    image: UploadFile,
    # run the func image_context first and then pass into here
    context: EventContext = Depends(image_context),
) -> dict:
    return await handle_image(image, context, getattr(request.app.state, "extractor", None))


# TODO: Handle audio maybe
@app.post("/audio")
async def receive_audio() -> dict:
    print("receive audio")
    return {"hi": "there"}
