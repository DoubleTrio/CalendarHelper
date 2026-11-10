import os
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from context import EventContext, image_context
from models import TextRequest
from commands import handle_image, handle_text
import flyer_service

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the three flyer models ONCE when the server starts (not per request).
    # CLIPCAL_SKIP_MODEL=1 starts the server without them (used by the tests).
    app.state.extractor = None if os.environ.get("CLIPCAL_SKIP_MODEL") == "1" else flyer_service.load_extractor()
    yield


# TODO: Add authentication and rate limiting before deployment.
app = FastAPI(title="ClipCal Backend", lifespan=lifespan)

# Firefox extension origins use a per-install UUID, not the manifest's add-on ID.
# Example: moz-extension://11111111-2222-4333-8444-555555555555
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"moz-extension://[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
    allow_methods=["POST"],
    allow_headers=["Content-Type"],
    allow_credentials=False,
)


@app.post("/text")
async def receive_text(request: TextRequest):
    return await handle_text(request.text, request)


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
