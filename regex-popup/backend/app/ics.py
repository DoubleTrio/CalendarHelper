"""
Minimal RFC 5545 writer for the .ics output. Standard library only.

Times are written as floating local times (no timezone), so the calendar app
shows them in the user's own timezone. Add VTIMEZONE support if we want to
handle multiple time zones later on.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone


def _esc(s: str) -> str:
    return (s.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,")
             .replace("\r\n", "\\n").replace("\n", "\\n"))


def _fold(line: str) -> str:
    out, cur, size = [], "", 0
    limit = 75
    for ch in line:
        n = len(ch.encode("utf-8"))
        if size + n > limit:
            out.append(cur)
            cur, size, limit = " ", 1, 75
        cur += ch
        size += n
    out.append(cur)
    return "\r\n".join(out)


def build_ics(events: list, stamp: datetime | None = None) -> str:
    """events: dicts with title, start, end, all_day, location, description,
    recurrence. start/end are datetime objects."""
    stamp = stamp or datetime.now(timezone.utc)
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Calendar Helper//EN",
             "CALSCALE:GREGORIAN", "METHOD:PUBLISH"]
    for ev in events:
        start = ev.get("start")
        if start is None:
            raise ValueError("Event has no start date.")
        title = ev.get("title") or "New event"
        uid = uuid.uuid5(uuid.NAMESPACE_URL, f"{title}|{start.isoformat()}")
        lines += ["BEGIN:VEVENT", f"UID:{uid}@calendar-helper",
                  f"DTSTAMP:{stamp.astimezone(timezone.utc):%Y%m%dT%H%M%SZ}"]
        if ev.get("all_day"):
            end = ev.get("end")
            end_day = (end.date() if end and end.date() > start.date()
                       else start.date() + timedelta(days=1))
            lines += [f"DTSTART;VALUE=DATE:{start:%Y%m%d}",
                      f"DTEND;VALUE=DATE:{end_day:%Y%m%d}"]
        else:
            end = ev.get("end")
            if end is None or end <= start:
                end = start + timedelta(hours=1)
            lines += [f"DTSTART:{start:%Y%m%dT%H%M%S}", f"DTEND:{end:%Y%m%dT%H%M%S}"]
        lines.append(f"SUMMARY:{_esc(title)}")
        if ev.get("location"):
            lines.append(f"LOCATION:{_esc(ev['location'])}")
        if ev.get("description"):
            lines.append(f"DESCRIPTION:{_esc(ev['description'])}")
        if ev.get("recurrence"):
            lines.append(f"RRULE:{ev['recurrence']}")
        lines.append("END:VEVENT")
    lines.append("END:VCALENDAR")
    return "\r\n".join(_fold(l) for l in lines) + "\r\n"
