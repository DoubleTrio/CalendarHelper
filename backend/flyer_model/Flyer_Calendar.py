# Turns the extracted flyer text ("SAT 14 MAR", "7-10 PM", "Every Friday") into values a calendar file needs
# (2027-03-14, 19:00, 22:00, an ICS repeat rule). Pure regex/rules, no PyTorch, so it can be tested on its own:
#
#   python Flyer_Calendar.py            ==> runs a few examples
#
# Things a flyer does NOT say are guessed, and every guess is listed in calendar['warnings'] so the app can ask the user:
#   - no year            ==> the next date (today or later) that matches; if a weekday is printed it must match that year's weekday
#   - 02/05/2021         ==> month/day or day/month? (DATE_ORDER, unless the printed weekday settles it)
#   - 7:00 - 10:00       ==> no am/pm: ASSUME_MERIDIEM
#   - only a start time  ==> the event lasts DEFAULT_DURATION_MIN minutes (1 hour); a repeating event or a run of days repeats that same block each day

import re
import uuid
from datetime import date, datetime, timedelta, timezone

DATE_ORDER = 'MDY'            # how to read 02/05/2021 when both orders are possible: 'MDY' (US) or 'DMY'
ASSUME_MERIDIEM = 'pm'        # for times with no am/pm, like "7:00 - 10:00"
DEFAULT_DURATION_MIN = 60     # length of the calendar event when the flyer gives only a start time

_MONTH = r'(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)'
_WEEKDAY = r'\b(monday|mon|tuesday|tues|tue|wednesday|wed|thursday|thurs|thur|thu|friday|fri|saturday|sat|sunday|sun)s?\b\.?'      # also plurals: Thursdays
_MONTH_NUM = {m: i + 1 for i, m in enumerate(['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'])}
_WD_NUM = {w: i for i, w in enumerate(['mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun'])}
_BYDAY = ['MO', 'TU', 'WE', 'TH', 'FR', 'SA', 'SU']
_WD_NAME = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']


def _month(s):
    return _MONTH_NUM[s[:3]]


def _valid(y, m, d):
    try:
        return date(y, m, d)
    except ValueError:
        return None


# ---------------------------------------------------------------------------------------------
# DATES
# ---------------------------------------------------------------------------------------------
def _pick_year(m, d, weekday, ref):
    """no year printed: the next date (today or later) that fits. With a printed weekday only years where it matches count, and a flyer
    that was just a few weeks ago is still taken as that year.  returns (date, note)"""
    cands = [c for c in (_valid(y, m, d) for y in range(ref.year - 1, ref.year + 4)) if c]
    if weekday is not None:
        ok = [c for c in cands if c.weekday() == weekday and ref - timedelta(days=400) <= c <= ref + timedelta(days=1500)]
        fut = [c for c in ok if c >= ref]
        if fut:
            return fut[0], None
        if ok:
            return ok[-1], 'the latest year where that weekday fits; that date has already passed'
    fut = [c for c in cands if c >= ref]
    return (fut[0] if fut else cands[-1]), (None if weekday is None else 'the weekday does not fit any nearby year')


def parse_date(text, ref=None):
    """text -> dict(start, end, weekday, warnings).  start/end are datetime.date or None."""
    ref = ref or date.today()
    out = dict(start=None, end=None, weekday=None, warnings=[])
    if not text:
        return out
    t = text.lower().replace('–', '-').replace('—', '-')
    t = re.sub(r'(\d)(st|nd|rd|th)\b', r'\1', t)
    wd = re.search(_WEEKDAY, t)
    if wd:
        out['weekday'] = _WD_NUM[wd.group(1)[:3]]
    t = re.sub(_WEEKDAY, ' ', t)
    noyear_note = None

    def build(mo, dd, yr, wday=None):
        nonlocal noyear_note
        if yr is not None:
            return _valid(yr, mo, dd)
        d_, note = _pick_year(mo, dd, wday, ref)
        noyear_note = noyear_note or 'no year on the flyer: assumed ' + str(d_.year) + (' (' + note + ')' if note else '')
        return d_

    # ranges:  "mar 27 - 29",  "apr 30 - may 2",  "27-29 mar"
    m = re.search(_MONTH + r'\.?\s+(\d{1,2})(?:,?\s+(\d{4}))?\s*-\s*(?:' + _MONTH + r'\.?\s+)?(\d{1,2})(?!\d|\s*(?::|[ap]\.?m))(?:,?\s+(\d{4}))?', t)
    if m:
        m1, d1, y1, m2, d2, y2 = m.groups()
        yr = int(y1 or y2) if (y1 or y2) else None
        start = build(_month(m1), int(d1), yr, out['weekday'])
        end = _valid(start.year, _month(m2 or m1), int(d2)) if start else None
        if start and end and end < start:
            end = _valid(start.year + 1, end.month, end.day)
        if start and end and end > start:
            out.update(start=start, end=end)
            if noyear_note:
                out['warnings'].append(noyear_note)
            return out
    m = re.search(r'(\d{1,2})\s*-\s*(\d{1,2})\s+' + _MONTH + r'(?:,?\s+(\d{4}))?', t)
    if m:
        d1, d2, mo, y = m.groups()
        start = build(_month(mo), int(d1), int(y) if y else None, out['weekday'])
        end = _valid(start.year, start.month, int(d2)) if start else None
        if start and end and end > start:
            out.update(start=start, end=end)
            if noyear_note:
                out['warnings'].append(noyear_note)
            return out

    # single dates
    m = re.search(r'\b(\d{4})-(\d{1,2})-(\d{1,2})\b', t)                                   # 2026-10-29
    if m:
        out['start'] = _valid(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    if not out['start']:
        m = re.search(_MONTH + r'\b\.?\s+(\d{1,2})\b(?!\s*:)(?:,?\s+(\d{4}))?', t)                # may 18 2025 / march 14
        if m:
            out['start'] = build(_month(m.group(1)), int(m.group(2)), int(m.group(3)) if m.group(3) else None, out['weekday'])
    if not out['start']:
        m = re.search(r'\b(\d{1,2})\s+(?:of\s+)?' + _MONTH + r'\b\.?(?:,?\s+(\d{4}))?', t)         # 14 march / sat 14 mar 2027
        if m:
            out['start'] = build(_month(m.group(2)), int(m.group(1)), int(m.group(3)) if m.group(3) else None, out['weekday'])
    if not out['start']:
        m = re.search(r'\b(\d{1,2})[/.\-](\d{1,2})(?:[/.\-](\d{2,4}))?\b', t)                     # 10/29/2026, 5.2.21, 3/14
        if m:
            a, b, c = int(m.group(1)), int(m.group(2)), m.group(3)
            yr = (int(c) + 2000 if len(c) <= 2 else int(c)) if c else None
            orders = [('MDY', a, b), ('DMY', b, a)]                  # (order, month, day)
            if DATE_ORDER == 'DMY':
                orders.reverse()
            opts = []
            for _, mo, dd in orders:
                if 1 <= mo <= 12 and 1 <= dd <= 31:
                    cand = build(mo, dd, yr, out['weekday'])
                    if cand:
                        opts.append(cand)
            if opts:
                first = opts[0]
                if len(opts) > 1 and opts[0] != opts[1]:
                    if out['weekday'] is not None and (opts[0].weekday() == out['weekday']) != (opts[1].weekday() == out['weekday']):
                        first = opts[0] if opts[0].weekday() == out['weekday'] else opts[1]       # the printed weekday settles it
                    else:
                        out['warnings'].append('ambiguous numeric date %s: read as %s' % (m.group(0), 'month/day' if first == opts[0] and DATE_ORDER == 'MDY' else 'day/month' if first == opts[0] else 'the other order'))
                out['start'] = first
    if out['start'] and noyear_note:
        out['warnings'].append(noyear_note)
    return out


# ---------------------------------------------------------------------------------------------
# TIMES
# ---------------------------------------------------------------------------------------------
_TOK = r'(\d{1,2})(?::(\d{2}))?\s*(am|pm)?'
_ENDWORD = r'(?:end|late|close|closing|till late|midnight)'


def _to_24(h, mi, mer):
    if mer == 'pm' and h < 12:
        h += 12
    if mer == 'am' and h == 12:
        h = 0
    return h, mi


def _clean_time_text(text):
    t = text.lower().replace('–', '-').replace('—', '-')
    t = re.sub(r'\b([ap])\.\s?m\b\.?', r'\1m', t)                      # p.m. -> pm
    t = re.sub(r"\bnoon\b", '12:00 pm', t)
    t = re.sub(r"\bmidnight\b", '12:00 am', t)
    t = re.sub(r"o'clock", '', t)
    return t


def _valid_tok(h, mi, a):
    return mi <= 59 and ((1 <= h <= 12) if a else (0 <= h <= 23))


def parse_time(text):
    """text -> dict(start 'HH:MM'|None, end, doors, all_day, end_next_day, warnings)"""
    out = dict(start=None, end=None, doors=None, all_day=False, end_next_day=False, warnings=[])
    if not text:
        return out
    t = _clean_time_text(text)
    if re.search(r'\ball[\s-]?day\b', t):
        out['all_day'] = True
        return out
    # "doors 6:30 pm" is not the start
    dm = re.search(r'\b(?:doors?|gates?|opens?)\s*(?:at|:)?\s*' + _TOK, t)
    if dm:
        h, mi, mer = int(dm.group(1)), int(dm.group(2) or 0), dm.group(3)
        out['_doors'] = (h, mi, mer)
        t = t[:dm.start()] + ' ' + t[dm.end():]
        t = re.sub(r'\b(?:starts?|begins?|show(?:time)?|from)\b', ' ', t)
    rng = re.search(r'(?<![\d:/.])' + _TOK + r'\s*(?:-|\bto\b|\buntil\b|\btill\b|\bthrough\b)\s*(?:' + _TOK + r'(?![\d:/])|' + _ENDWORD + r')', t)
    single = re.search(r'(?<![\d:/.])' + _TOK + r'(?![\d:/])', t)
    toks = None
    if rng:
        h1, m1, a1 = int(rng.group(1)), int(rng.group(2) or 0), rng.group(3)
        end_tok = (int(rng.group(4)), int(rng.group(5) or 0), rng.group(6)) if rng.group(4) is not None else None
        if _valid_tok(h1, m1, a1) and (end_tok is None or _valid_tok(*end_tok)):
            toks = ((h1, m1, a1), end_tok)
    if toks is None:
        for single in re.finditer(r'(?<![\d:/.])' + _TOK + r'(?![\d:/])', t):           # first number that can really be a time
            tok = (int(single.group(1)), int(single.group(2) or 0), single.group(3))
            if _valid_tok(*tok):
                toks = (tok, None)
                break
    if toks is None and '_doors' in out:
        toks = (out['_doors'], None)
        out['warnings'].append('only a door time was found: used it as the start')
    out.pop('_doors', None)
    if toks is None:
        return out
    tok_raw = {}                                   # (hour, minute) -> written with a leading zero and minutes, like 08:45
    for mm in re.finditer(r'(?<![\d:/.])(0\d):(\d{2})(?![\d:/])', t):
        tok_raw[(int(mm.group(1)), int(mm.group(2)))] = True
    (h1, m1, a1), end_tok = toks

    def looks24(tok):
        # 24-hour clock: an hour of 13+ (or 0), or a leading zero with minutes ("08:45"); only when there is no am/pm
        h, mi, a = tok
        return a is None and (h >= 13 or h == 0 or tok_raw.get((h, mi), False))

    guessed = False
    if end_tok is None:
        if a1 is None and not looks24((h1, m1, a1)):
            a1, guessed = ASSUME_MERIDIEM, True
        sh, sm = _to_24(h1, m1, a1)
        out['start'] = '%02d:%02d' % (sh, sm)
    else:
        h2, m2, a2 = end_tok
        mins = lambda h, mi, a: _to_24(h, mi, a)[0] * 60 + mi
        if a1 is None and a2 is None and (looks24((h1, m1, a1)) or looks24((h2, m2, a2))):
            sh, sm, eh, em = h1, m1, h2, m2                                       # 14:00 - 15:30
        else:
            if a1 is None and a2 is not None:                                     # "7-10 PM": the start shares the end's am/pm unless that makes it later
                a1 = a2
                if mins(h1, m1, a1) > mins(h2, m2, a2):
                    a1 = 'am' if a2 == 'pm' else 'pm'
            elif a1 is not None and a2 is None:                                   # "7 PM - 10"
                a2 = a1
                if mins(h2, m2, a2) <= mins(h1, m1, a1):
                    a2 = 'am' if a1 == 'pm' else 'pm'
            elif a1 is None and a2 is None:                                       # "7:00 - 10:00": try the readings in order of how natural they are
                guessed = True
                other = 'am' if ASSUME_MERIDIEM == 'pm' else 'pm'
                best = None
                for pr_s, sm_ in enumerate((ASSUME_MERIDIEM, other)):
                    for pr_e, em_ in enumerate((sm_, 'am' if sm_ == 'pm' else 'pm')):
                        d_ = mins(h2, m2, em_) - mins(h1, m1, sm_)
                        if 0 < d_ <= 12 * 60 and (best is None or (pr_s, pr_e) < best[0]):
                            best = ((pr_s, pr_e), sm_, em_)
                a1, a2 = (best[1], best[2]) if best else (ASSUME_MERIDIEM, ASSUME_MERIDIEM)
            sh, sm = _to_24(h1, m1, a1)
            eh, em = _to_24(h2, m2, a2)
        out['start'], out['end'] = '%02d:%02d' % (sh, sm), '%02d:%02d' % (eh, em)
        if eh * 60 + em <= sh * 60 + sm:
            out['end_next_day'] = True
    if guessed:
        out['warnings'].append('no am/pm on the flyer: assumed ' + ASSUME_MERIDIEM.upper())
    return out


# ---------------------------------------------------------------------------------------------
# REPEATS
# ---------------------------------------------------------------------------------------------
_ORD = {'first': 1, '1st': 1, 'second': 2, '2nd': 2, 'third': 3, '3rd': 3, 'fourth': 4, '4th': 4, 'last': -1}


def make_rrule(rec):
    """rec = the 'recurrence' dict from extract_recurrence() -> ICS RRULE string (without 'RRULE:') or None"""
    if not rec or not rec.get('is_recurring'):
        return None
    wd = _BYDAY[_WD_NUM[rec['weekday'][:3].lower()]] if rec.get('weekday') else None
    f = rec.get('frequency')
    if f == 'weekly':
        return 'FREQ=WEEKLY' + (';BYDAY=' + wd if wd else '')
    if f == 'biweekly':
        return 'FREQ=WEEKLY;INTERVAL=2' + (';BYDAY=' + wd if wd else '')
    if f == 'daily':
        return 'FREQ=DAILY'
    if f == 'monthly':
        o = re.search(r'\b(first|second|third|fourth|last|1st|2nd|3rd|4th)\b', (rec.get('evidence') or '').lower())
        return 'FREQ=MONTHLY' + (';BYDAY=%d%s' % (_ORD[o.group(1)], wd) if o and wd else '')
    return None


# ---------------------------------------------------------------------------------------------
# PUTTING IT TOGETHER
# ---------------------------------------------------------------------------------------------
_WD_RANGE = re.compile(_WEEKDAY + r'\s*(?:-|to|through|thru)\s*' + _WEEKDAY)


def weekday_set(text):
    """every day of the week a text names, in order: "Tuesdays and Thursdays", "Mon, Wed & Fri", "Mon-Fri", "weekdays" -> [0..6]"""
    t = (text or '').lower().replace('–', '-').replace('—', '-')
    days = []
    if re.search(r'\bweekdays\b', t):
        days += [0, 1, 2, 3, 4]
    if re.search(r'\bweekends?\b', t):
        days += [5, 6]
    for m in _WD_RANGE.finditer(t):
        i, j = _WD_NUM[m.group(1)[:3]], _WD_NUM[m.group(2)[:3]]
        days += [(i + k) % 7 for k in range((j - i) % 7 + 1)]
    t = _WD_RANGE.sub(' ', t)
    days += [_WD_NUM[m.group(1)[:3]] for m in re.finditer(_WEEKDAY, t)]
    return sorted(set(days))


def normalize_calendar(date_text, time_text, recurrence=None, ref=None):
    """-> dict(start_date, end_date, last_date, start_time, end_time, end_time_guessed, all_day, multi_day, rrule, warnings)  (None where unknown)

    Rules for what the flyer does not say:
      * a start time but no end time  ==> the event lasts DEFAULT_DURATION_MIN (1 hour); end_time_guessed is True
      * an event that repeats ("Thursdays at 10", "Tue & Thu 6 PM", "Mon-Fri 9-5") ==> the same block (start..end) on every one of those days (rrule)
      * a run of dates with a time ("Mar 27-29, 11 AM")                              ==> the same block on each day (daily rrule), not one long event
      * a date but no time                                                          ==> all-day event"""
    ref = ref or date.today()
    cal = dict(start_date=None, end_date=None, last_date=None, start_time=None, end_time=None, end_time_guessed=False,
               all_day=False, multi_day=False, rrule=None, warnings=[])
    d = parse_date(date_text, ref)
    cal['warnings'] += d['warnings']
    rec = recurrence if (recurrence and recurrence.get('is_recurring') and recurrence.get('source') in ('date', None)) else None
    start, end = d['start'], d['end']
    days = weekday_set(date_text)
    low = (date_text or '').lower()
    rrule, series = None, False

    if start is None:                                            # no calendar date: "Every Friday", "Tue & Thu", "Mon-Fri", "daily"
        dl = None
        if (rec and rec.get('frequency') == 'daily') or re.search(r'\bdaily\b|\bevery\s*day\b', low):
            start, rrule, dl = ref, 'FREQ=DAILY', 'every day'
        elif rec and rec.get('frequency') == 'monthly':
            wd = _WD_NUM[rec['weekday'][:3].lower()] if rec.get('weekday') else ref.weekday()
            start, rrule, dl = ref + timedelta(days=(wd - ref.weekday()) % 7), make_rrule(rec), 'a monthly ' + _WD_NAME[wd]
        elif (rec and rec.get('frequency') in ('weekly', 'biweekly')) or len(days) >= 2:
            wl = days or ([_WD_NUM[rec['weekday'][:3].lower()]] if rec and rec.get('weekday') else [])
            if wl:
                start = min(ref + timedelta(days=(w - ref.weekday()) % 7) for w in wl)
                interval = 2 if rec and rec.get('frequency') == 'biweekly' else 1
                rrule = 'FREQ=WEEKLY' + (';INTERVAL=2' if interval == 2 else '') + ';BYDAY=' + ','.join(_BYDAY[w] for w in wl)
                dl = ' / '.join(_WD_NAME[w] for w in wl)
        if start is not None:
            series = True
            cal['warnings'].append('repeating event with no start date: the first one is the next ' + dl)
    elif rec:                                                    # a date AND a repeat ("Every Thursday, starting Oct 8")
        rrule = make_rrule(rec)
        if rec.get('frequency') == 'weekly' and len(days) >= 2:
            rrule = 'FREQ=WEEKLY;BYDAY=' + ','.join(_BYDAY[w] for w in days)
        series = True
    elif recurrence and recurrence.get('is_recurring'):
        cal['warnings'].append('the %s mentions repeating (%r): not added as a repeat rule' % (recurrence.get('source'), recurrence.get('evidence')))

    tm = parse_time(time_text) if time_text else parse_time('')
    if not tm['start'] and not tm['all_day'] and date_text:     # the time sometimes sits in the date line ("THURSDAY, OCT 8TH - 7 P.M.")
        rest = re.sub(_WEEKDAY, ' ', low)
        rest = re.sub(_MONTH + r'\.?\s+\d{1,2}(?:st|nd|rd|th)?\s*-\s*(?:' + _MONTH + r'\.?\s+)?\d{1,2}(?:st|nd|rd|th)?(?!\d|\s*(?::|[ap]\.?m))(?:,?\s+\d{4})?|\d{1,2}\s*-\s*\d{1,2}\s+' + _MONTH + r'\.?(?:,?\s+\d{4})?', ' ', rest)
        rest = re.sub(_MONTH + r'\.?\s+\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?|\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?' + _MONTH + r'\.?(?:,?\s+\d{4})?|\d{1,4}[/.\-]\d{1,2}(?:[/.\-]\d{2,4})?', ' ', rest)
        tm = parse_time(rest)
    cal['warnings'] += tm['warnings']
    cal['start_time'], cal['end_time'] = tm['start'], tm['end']
    end_next_day = tm['end_next_day']
    if cal['start_time'] and not cal['end_time']:                # RULE: a start time with no end time lasts DEFAULT_DURATION_MIN
        sh, sm = (int(x) for x in cal['start_time'].split(':'))
        total = sh * 60 + sm + DEFAULT_DURATION_MIN
        cal['end_time'] = '%02d:%02d' % ((total // 60) % 24, total % 60)
        cal['end_time_guessed'] = True
        end_next_day = total >= 24 * 60
        cal['warnings'].append('no end time on the flyer: assumed it lasts %d minutes' % DEFAULT_DURATION_MIN)

    timed = bool(cal['start_time']) and not tm['all_day']
    if start is None:
        cal['warnings'].append('could not read a date from %r' % date_text)
    else:
        last = end or start
        cal['start_date'], cal['last_date'] = start.isoformat(), last.isoformat()
        cal['multi_day'] = last > start
        if cal['multi_day'] and timed and rrule is None:         # RULE: the same block on every day of the run
            rrule = 'FREQ=DAILY;COUNT=%d' % ((last - start).days + 1)
            cal['warnings'].append('%d-day event with a time: the same %s-%s block repeats on each day' % ((last - start).days + 1, cal['start_time'], cal['end_time']))
            cal['end_date'] = (start + timedelta(days=1 if end_next_day else 0)).isoformat()
        elif cal['multi_day']:
            cal['end_date'] = last.isoformat()                   # all-day span
        else:
            cal['end_date'] = (start + timedelta(days=1 if end_next_day else 0)).isoformat()
        if start < ref and not series:
            cal['warnings'].append('the date is in the past')
    cal['all_day'] = bool(tm['all_day'] or (start is not None and not timed))
    cal['rrule'] = rrule
    return cal


# ---------------------------------------------------------------------------------------------
# ICS FILE
# ---------------------------------------------------------------------------------------------
def _esc(s):
    return (s or '').replace('\\', '\\\\').replace(';', '\\;').replace(',', '\\,').replace('\r\n', '\n').replace('\n', '\\n')


def _fold(line):
    # RFC 5545: lines are at most 75 octets, continuation lines start with a space
    raw, out = line.encode('utf-8'), []
    while len(raw) > 75:
        cut = 75
        while cut > 0 and (raw[cut] & 0xC0) == 0x80:      # do not split a multi-byte character
            cut -= 1
        out.append(raw[:cut].decode('utf-8'))
        raw = b' ' + raw[cut:]
    out.append(raw.decode('utf-8'))
    return '\r\n'.join(out)


def build_ics(events):
    """events: one or a list of dicts with title, location, description and calendar (from normalize_calendar).
    Times are 'floating' (no time zone): a calendar shows them as the viewer's local time.  Returns the ICS text or None."""
    events = [events] if isinstance(events, dict) else events
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    lines = ['BEGIN:VCALENDAR', 'VERSION:2.0', 'PRODID:-//Flyer Extractor//EN', 'CALSCALE:GREGORIAN']
    n = 0
    for ev in events:
        c = ev.get('calendar') or {}
        if not c.get('start_date'):
            continue
        n += 1
        sd = date.fromisoformat(c['start_date'])
        ed = date.fromisoformat(c['end_date'] or c['start_date'])
        lines += ['BEGIN:VEVENT', 'UID:%s@flyer-extractor' % uuid.uuid4(), 'DTSTAMP:' + stamp, 'SUMMARY:' + _esc(ev.get('title'))]
        if c.get('all_day'):
            lines += ['DTSTART;VALUE=DATE:' + sd.strftime('%Y%m%d'), 'DTEND;VALUE=DATE:' + (ed + timedelta(days=1)).strftime('%Y%m%d')]
        else:
            start = datetime.combine(sd, datetime.strptime(c['start_time'], '%H:%M').time())
            if c.get('end_time'):
                end = datetime.combine(ed, datetime.strptime(c['end_time'], '%H:%M').time())
            else:
                end = start + timedelta(minutes=DEFAULT_DURATION_MIN)
            lines += ['DTSTART:' + start.strftime('%Y%m%dT%H%M%S'), 'DTEND:' + end.strftime('%Y%m%dT%H%M%S')]
        if c.get('rrule'):
            lines.append('RRULE:' + c['rrule'])
        if ev.get('location'):
            lines.append('LOCATION:' + _esc(ev['location']))
        if ev.get('description'):
            lines.append('DESCRIPTION:' + _esc(ev['description']))
        lines.append('END:VEVENT')
    lines.append('END:VCALENDAR')
    return '\r\n'.join(_fold(l) for l in lines) + '\r\n' if n else None


if __name__ == '__main__':
    ref = date(2026, 11, 2)
    rec = lambda f, w, e: dict(is_recurring=True, frequency=f, weekday=w, evidence=e, source='date')
    for d_, t_, r_ in [('10/29/2026', '7:00 - 10:00', None), ('Saturday, March 14', '9pm', None), ('Thursdays', '10', rec('weekly', 'Thursday', 'Thursdays')),
                       ('Tuesdays and Thursdays', '6 PM', rec('weekly', 'Tuesday', 'Tuesdays')), ('Mon-Fri', '9 AM - 5 PM', None),
                       ('Sat-Mon, Mar 27-29', '11 AM', None), ('Friday 24 December', '9:00 - END', None), ('SAT 14 MAR', '11:30 PM', None), ('SAT 14 MAR', '', None)]:
        c = normalize_calendar(d_, t_, r_, ref)
        print(repr(d_), repr(t_), '->', {k: v for k, v in c.items() if k not in ('multi_day', 'warnings') and v not in (None, False)}, c['warnings'])
