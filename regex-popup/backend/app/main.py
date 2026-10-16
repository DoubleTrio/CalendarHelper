# FastAPI backend. Run: uvicorn app.main:app --reload --port 8000
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .extract import extract_draft, extract_from_image
from .ics import build_ics

app = FastAPI(title="Calendar Helper")

# Dev only: lets the extension popup (moz-extension:// or chrome-extension://)
# call the API. Restrict origins before deploying anywhere.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                   allow_headers=["*"])


class ParseRequest(BaseModel):
    text: str
    now: Optional[datetime] = None  # the user's local time; used for "tomorrow" etc.
    prefer_evening: bool = False


class FlagModel(BaseModel):
    field: str
    message: str
    assumed: Optional[str] = None
    severity: str = "ask"


class EventModel(BaseModel):
    title: str
    start: Optional[datetime] = None
    end: Optional[datetime] = None
    all_day: bool = False
    location: Optional[str] = None
    description: Optional[str] = None
    recurrence: Optional[str] = None


class DraftModel(EventModel):
    flags: list[FlagModel] = []
    needs_confirmation: bool = True


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/parse-text", response_model=DraftModel)
def parse_text(req: ParseRequest):
    return asdict(extract_draft(req.text, req.now, req.prefer_evening))


@app.post("/parse-image", response_model=DraftModel)
async def parse_image(request: Request):
    data = await request.body()
    try:
        return asdict(extract_from_image(data, request.headers.get("content-type", "")))
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc))


@app.post("/export/ics")
def export_ics(event: EventModel):
    try:
        body = build_ics([event.model_dump()])
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return Response(content=body, media_type="text/calendar",
                    headers={"Content-Disposition": 'attachment; filename="event.ics"'})
