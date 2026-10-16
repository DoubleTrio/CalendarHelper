"""
Rule-based baseline for pulling dates, times and recurrence out of text.

This is just a very simple implementation so I can see if pop up looks good! 
We can maybe use this to test against LLM extractor in evaluation though as
a non-LLM baseline? (or maybe we just use two different llms?)

Every guess it makes is recorded as a flag. Flags with severity "ask" mean the
UI should make the user confirm that field. Severity "info" flags are shown but do not
block anything.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, time, timedelta
from typing import Optional

_MONTH = (r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|"
          r"aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
_WEEKDAY = (r"(mon(?:day)?|tue(?:s(?:day)?)?|wed(?:nesday)?|thu(?:r(?:s(?:day)?)?)?|"
            r"fri(?:day)?|sat(?:urday)?|sun(?:day)?)")
_MER = r"(a\.?m\.?|p\.?m\.?)"

ISO_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
NUM_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b")
MD_RE = re.compile(
    rf"\b{_MONTH}\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?:,?\s*(\d{{4}}))?", re.I)
WD_RE = re.compile(rf"\b{_WEEKDAY}\b", re.I)
REL_DAY_RE = re.compile(r"\b(today|tomorrow|tonight)\b", re.I)
NEXT_WEEK_RE = re.compile(
    rf"\bnext\s+week(?:\s*,?\s*(?:on\s+)?{_WEEKDAY}\b)?", re.I)
THIS_NEXT_WD_RE = re.compile(rf"(?:\b(this|next|on)\s+)?\b{_WEEKDAY}\b", re.I)
REC_RE = re.compile(
    r"\bevery\s+(?:(\d+|two|three|four|other)\s+)?(day|week|month|year)s?\b", re.I)
REC_WD_RE = re.compile(rf"\bevery\s+{_WEEKDAY}\b", re.I)
REC_WORD_RE = re.compile(r"\b(daily|weekly|monthly|yearly)\b", re.I)
NOON_RE = re.compile(r"\b(noon|midnight)\b", re.I)
TIME_RANGE_RE = re.compile(
    rf"(?<![\w:/])(\d{{1,2}})(?::(\d{{2}}))?\s*{_MER}?\s*(?:-|–|—|to|until)\s*"
    rf"(\d{{1,2}})(?::(\d{{2}}))?\s*{_MER}?(?![\w:/])", re.I)
TIME_ONE_RE = re.compile(
    rf"(?:(?<!\w)(at|@)\s*)?(?<![\w:/])(\d{{1,2}})(?::(\d{{2}}))?\s*{_MER}?(?![\w:/])",
    re.I)

_NUMWORDS = {"two": 2, "three": 3, "four": 4, "other": 2}
_FREQ = {"day": "DAILY", "week": "WEEKLY", "month": "MONTHLY", "year": "YEARLY",
         "daily": "DAILY", "weekly": "WEEKLY", "monthly": "MONTHLY",
         "yearly": "YEARLY"}
_BYDAY = ["MO", "TU", "WE", "TH", "FR", "SA", "SU"]


@dataclass
class Flag:
    field: str
    message: str
    assumed: Optional[str] = None
    severity: str = "ask"  # "ask" = user should confirm, "info" = FYI


@dataclass
class TimeParse:
    day: Optional[date] = None
    start: Optional[time] = None
    end: Optional[time] = None
    recurrence: Optional[str] = None
    flags: list = field(default_factory=list)
    spans: list = field(default_factory=list)  # (start, end) of consumed text
    masked: str = ""  # original text with consumed parts blanked out


def _weekday_index(word: str) -> int:
    return {"mon": 0, "tue": 1, "wed": 2, "thu": 3, "fri": 4, "sat": 5,
            "sun": 6}[word[:3].lower()]


def _month_index(word: str) -> int:
    names = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep",
             "oct", "nov", "dec"]
    return names.index(word[:3].lower()) + 1


def _fmt_date(d: date) -> str:
    return f"{d:%b} {d.day}"


def _fmt_time(t: time) -> str:
    h12 = t.hour % 12 or 12
    return f"{h12}:{t.minute:02d} {'PM' if t.hour >= 12 else 'AM'}"


def _upcoming(today: date, wd: int, include_today: bool = True) -> date:
    delta = (wd - today.weekday()) % 7
    if delta == 0 and not include_today:
        delta = 7
    return today + timedelta(days=delta)


def _monday_next_week(today: date) -> date:
    return today - timedelta(days=today.weekday()) + timedelta(days=7)


def _infer_year(month: int, day: int, today: date, weekday: Optional[int]):
    cands = []
    for y in (today.year - 1, today.year, today.year + 1):
        try:
            cands.append(date(y, month, day))
        except ValueError:
            pass
    if not cands:
        return None, "invalid"
    nearest = lambda ds: min(ds, key=lambda d: abs((d - today).days))  # noqa: E731
    if weekday is not None:
        match = [d for d in cands if d.weekday() == weekday]
        if match:
            return nearest(match), "weekday"
        return nearest(cands), "weekday-mismatch"
    return nearest(cands), "nearest"


class _Scan:
    """Holds the text and blanks out pieces as they are consumed."""

    def __init__(self, text: str):
        self.text = text
        self.work = text
        self.spans: list = []

    def search(self, rx: re.Pattern):
        return rx.search(self.work)

    def consume(self, m: re.Match, group: int = 0):
        s, e = m.span(group)
        self.spans.append((s, e))
        self.work = self.work[:s] + " " * (e - s) + self.work[e:]


def _apply_mer(h: int, mer: str) -> int:
    if mer == "pm" and h < 12:
        return h + 12
    if mer == "am" and h == 12:
        return 0
    return h


def _norm_mer(mer: Optional[str]) -> Optional[str]:
    return mer.lower().replace(".", "") if mer else None


def _guess_pm(h: int, prefer_evening: bool) -> tuple:
    """Return (meridiem, severity) for an hour with no AM/PM."""
    if h == 12 or 1 <= h <= 6:
        return "pm", "info"
    if prefer_evening:
        return "pm", "info"
    return "am", "ask"


def _parse_times(scan: _Scan, tp: TimeParse, prefer_evening: bool) -> None:
    noon = scan.search(NOON_RE)
    if noon:
        tp.start = time(12, 0) if noon.group(1).lower() == "noon" else time(0, 0)
        scan.consume(noon)
        return

    m = scan.search(TIME_RANGE_RE)
    if m:
        h1, m1, mer1, h2, m2, mer2 = m.groups()
        mer1, mer2 = _norm_mer(mer1), _norm_mer(mer2)
        if (m1 or m2 or mer1 or mer2) and int(h1) <= 23 and int(h2) <= 23:
            _resolve_range(int(h1), int(m1 or 0), mer1, int(h2), int(m2 or 0),
                           mer2, tp, prefer_evening)
            scan.consume(m)
            return

    for m in TIME_ONE_RE.finditer(scan.work):
        prefix, h, mi, mer = m.groups()
        h, mi, mer = int(h), int(mi or 0), _norm_mer(mer)
        if not (mi or m.group(3) or mer or prefix) or h > 23 or mi > 59:
            continue
        if mer:
            tp.start = time(_apply_mer(h, mer), mi)
        elif h > 12 or h == 0:
            tp.start = time(h, mi)
        else:
            guess, sev = _guess_pm(h, prefer_evening)
            tp.start = time(_apply_mer(h, guess), mi)
            tp.flags.append(Flag("time", "No AM/PM was given.",
                                 _fmt_time(tp.start), sev))
        scan.consume(m)
        return


def _resolve_range(h1, m1, mer1, h2, m2, mer2, tp, prefer_evening):
    mins = lambda h, m: h * 60 + m  # noqa: E731
    if mer1 or mer2:
        if mer1:
            s = _apply_mer(h1, mer1)
            e = _apply_mer(h2, mer2 or mer1)
            if not mer2 and mins(e, m2) <= mins(s, m1):
                e = _apply_mer(h2, "pm" if mer1 == "am" else "am")
        else:
            e = _apply_mer(h2, mer2)
            s = _apply_mer(h1, mer2)
            if mins(s, m1) >= mins(e, m2):
                s = _apply_mer(h1, "am" if mer2 == "pm" else "pm")
        tp.start, tp.end = time(s % 24, m1), time(e % 24, m2)
        return
    if h1 > 12 or h2 > 12 or h1 == 0:  # looks like 24-hour time
        tp.start, tp.end = time(h1, m1), time(h2, m2)
        return
    guess, sev = _guess_pm(h1, prefer_evening)
    s = _apply_mer(h1, guess)
    e = _apply_mer(h2, guess)
    if mins(e, m2) <= mins(s, m1):
        e += 12
    tp.start, tp.end = time(s % 24, m1), time(e % 24, m2)
    tp.flags.append(Flag("time", "No AM/PM was given.",
                         f"{_fmt_time(tp.start)} to {_fmt_time(tp.end)}", sev))


def _parse_recurrence(scan: _Scan, tp: TimeParse, today: date) -> None:
    m = scan.search(REC_WD_RE)
    if m:
        wd = _weekday_index(m.group(1))
        tp.recurrence = f"FREQ=WEEKLY;BYDAY={_BYDAY[wd]}"
        tp.day = _upcoming(today, wd)
        scan.consume(m)
        return
    m = scan.search(REC_RE)
    if m:
        n, unit = m.groups()
        interval = 1
        if n:
            interval = int(n) if n.isdigit() else _NUMWORDS[n.lower()]
        tp.recurrence = f"FREQ={_FREQ[unit.lower()]}" + (
            f";INTERVAL={interval}" if interval > 1 else "")
        scan.consume(m)
        return
    m = scan.search(REC_WORD_RE)
    if m:
        tp.recurrence = f"FREQ={_FREQ[m.group(1).lower()]}"
        scan.consume(m)


def _parse_day(scan: _Scan, tp: TimeParse, today: date,
               prefer_evening_box: list) -> None:
    if tp.day is not None:  # already set by "every <weekday>"
        return

    m = scan.search(ISO_RE)
    if m:
        try:
            tp.day = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            tp.flags.append(Flag("date", "That isn't a valid date."))
        scan.consume(m)
        return

    month = dayno = year = None
    m = scan.search(NUM_RE)
    if m:
        a, b, y = int(m.group(1)), int(m.group(2)), m.group(3)
        month, dayno = (a, b) if a <= 12 else (b, a)
        year = (2000 + int(y)) if y and len(y) == 2 else (int(y) if y else None)
    else:
        m = scan.search(MD_RE)
        if m:
            month, dayno = _month_index(m.group(1)), int(m.group(2))
            year = int(m.group(3)) if m.group(3) else None

    if m:
        scan.consume(m)
        wd_m = scan.search(WD_RE)
        weekday = _weekday_index(wd_m.group(1)) if wd_m else None
        if wd_m:
            scan.consume(wd_m)
        if year:
            try:
                tp.day = date(year, month, dayno)
            except ValueError:
                tp.flags.append(Flag("date", "That isn't a valid date."))
                return
        else:
            tp.day, basis = _infer_year(month, dayno, today, weekday)
            if tp.day is None:
                tp.flags.append(Flag("date", "That isn't a valid date."))
                return
            if basis == "weekday":
                tp.flags.append(Flag("date", "Year not shown; matched it to the weekday.",
                                     str(tp.day.year), "info"))
            elif basis == "weekday-mismatch":
                tp.flags.append(Flag("date", "The weekday doesn't match that date.",
                                     tp.day.isoformat(), "ask"))
            else:
                tp.flags.append(Flag("date", "Year not shown; used the closest one.",
                                     str(tp.day.year), "info"))
        return

    m = scan.search(REL_DAY_RE)
    if m:
        word = m.group(1).lower()
        tp.day = today + timedelta(days=1 if word == "tomorrow" else 0)
        if word == "tonight":
            prefer_evening_box[0] = True
        scan.consume(m)
        return

    m = scan.search(NEXT_WEEK_RE)
    if m:
        scan.consume(m)
        if m.group(1):
            tp.day = _monday_next_week(today) + timedelta(days=_weekday_index(m.group(1)))
        else:
            tp.flags.append(Flag("date", "Which day next week?"))
        return

    m = scan.search(THIS_NEXT_WD_RE)
    if m:
        qualifier, word = (m.group(1) or "").lower(), m.group(2)
        wd = _weekday_index(word)
        ahead = _upcoming(today, wd)
        if qualifier == "next":
            tp.day = _monday_next_week(today) + timedelta(days=wd)
            if today < ahead < _monday_next_week(today):
                tp.flags.append(Flag(
                    "date",
                    f"\"Next {word.capitalize()}\" could mean {_fmt_date(ahead)} "
                    f"or {_fmt_date(tp.day)}.", _fmt_date(tp.day), "ask"))
        else:
            tp.day = ahead
        scan.consume(m)


def parse_when(text: str, today: date, prefer_evening: bool = False) -> TimeParse:
    """Extract date, time and recurrence from free text.

    today: the user's local date (needed for "tomorrow", "next monday", ...).
    prefer_evening: set True for flyers, where 7-11 without AM/PM is almost
    always PM.
    """
    tp = TimeParse()
    scan = _Scan(text)
    evening = [prefer_evening]

    _parse_recurrence(scan, tp, today)
    _parse_day(scan, tp, today, evening)
    _parse_times(scan, tp, evening[0])

    if tp.day is not None and tp.day < today:
        tp.flags.append(Flag("date", "This date is already in the past.",
                             tp.day.isoformat(), "ask"))
    tp.spans = sorted(scan.spans)
    tp.masked = scan.work
    return tp
