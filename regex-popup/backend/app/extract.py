"""
Turn free text into an EventDraft.

**rn this uses only the rule-based parser in timeparse.py. 
TODO: The LLM/VLM extractor (title, location, multi-event flyers, 
image input) would plug in here!
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Optional

from .timeparse import Flag, parse_when

_LEAD = re.compile(
    r"^\s*(?:please\s+)?(?:add|schedule|create|set up|book|remind me to)\s+"
    r"(?:an?\s+|the\s+|my\s+)?(?:event\s+)?(?:called\s+|named\s+)?", re.I)
_EDGE = re.compile(
    r"^(?:on|at|from|starting|start|every|in|to|until|for|and)\s+|"
    r"\s+(?:on|at|from|starting|start|every|in|to|until|for|and)$", re.I)
_LOC = re.compile(r"(?:@\s*(?=[A-Za-z])|\blocation:\s*|\bwhere:\s*)([^\n;]+)", re.I)


@dataclass
class EventDraft:
    title: str
    start: Optional[datetime]
    end: Optional[datetime]
    all_day: bool
    location: Optional[str]
    description: str
    recurrence: Optional[str]
    flags: list = field(default_factory=list)
    needs_confirmation: bool = True


def _clean_title(text: str, spans: list) -> str:
    chars = list(text)
    for s, e in spans:
        for i in range(s, e):
            chars[i] = " "
    t = re.sub(r"\s+", " ", "".join(chars)).strip(" -–—,;:.")
    t = _LEAD.sub("", t)
    prev = None
    while prev != t:
        prev = t
        t = _EDGE.sub("", t).strip(" -–—,;:.")
    return (t[:1].upper() + t[1:]) if t else "New event"


def extract_draft(text: str, now: Optional[datetime] = None,
                  prefer_evening: bool = False) -> EventDraft:
    now = now or datetime.now()
    tp = parse_when(text, now.date(), prefer_evening)

    spans = list(tp.spans)
    location = None
    m = _LOC.search(tp.masked)
    if m:
        location = m.group(1).strip() or None
        spans.append(m.span())

    flags = list(tp.flags)
    start = end = None
    all_day = False
    if tp.day is not None:
        if tp.start is not None:
            start = datetime.combine(tp.day, tp.start)
            if tp.end is not None:
                end = datetime.combine(tp.day, tp.end)
            else:
                end = start + timedelta(hours=1)
                flags.append(Flag("time", "No end time given.", "1 hour long", "info"))
        else:
            all_day = True
            start = datetime.combine(tp.day, time(0, 0))
            flags.append(Flag("time", "No time given.", "all-day event", "ask"))
    elif not any(f.field == "date" for f in flags):
        flags.append(Flag("date", "No date found."))

    return EventDraft(
        title=_clean_title(text, spans),
        start=start, end=end, all_day=all_day, location=location,
        description=text.strip(), recurrence=tp.recurrence, flags=flags,
        needs_confirmation=start is None or any(f.severity == "ask" for f in flags),
    )


def extract_from_image(data: bytes, content_type: str) -> EventDraft:
    """TODO: vision-language model + QR decoding, then reuse extract_draft."""
    raise NotImplementedError("Flyer reading is not built yet.")
