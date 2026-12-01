"""Compare calendar coverage rather than RRULE spelling or event grouping.

Finite schedules are expanded completely, up to 2,000 slots. Unbounded rules
are compared over a shared five-year horizon and must remain unbounded on both
sides. That is a bounded behavioral check, not proof of equivalence forever.
All-day spans become individual covered days; duplicate coverage is retained.
"""

import json
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from dateutil.relativedelta import relativedelta
from dateutil.rrule import rrulestr

MAX_SLOTS = 2000


def _start(event):
    boundary = event['start']
    if 'date' in boundary:
        return datetime.fromisoformat(boundary['date'])
    return datetime.fromisoformat(boundary['dateTime'].replace('Z', '+00:00')).astimezone(ZoneInfo(boundary['timeZone']))


def _metadata(event, compare_titles):
    reminders = event.get('reminders')
    if reminders:
        reminders = {**reminders, 'overrides': sorted(reminders.get('overrides', []),
                     key=lambda r: (r['method'], r['minutes']))}
    fields = {'location': ' '.join((event.get('location') or '').casefold().split()),
              'reminders': reminders,
              'timezones': [event.get(side, {}).get('timeZone') for side in ('start', 'end')]}
    if compare_titles:
        fields['summary'] = event.get('summary')
    return json.dumps(fields, sort_keys=True)


def _expand(events, horizon, compare_titles):
    slots = Counter()
    unbounded = False
    for event in events:
        start = _start(event)
        all_day = 'date' in event['start']
        end = (datetime.fromisoformat(event['end']['date']) if all_day else
               datetime.fromisoformat(event['end']['dateTime'].replace('Z', '+00:00')).astimezone(start.tzinfo))
        duration = end.replace(tzinfo=None) - start.replace(tzinfo=None)
        if duration <= timedelta(0):
            raise ValueError('Nonpositive event duration')
        rules = event.get('recurrence') or []
        infinite = False
        if rules:
            if len(rules) != 1 or not rules[0].startswith('RRULE:'):
                raise ValueError('Only single RRULE expressions are supported')
            components = dict(part.split('=', 1) for part in rules[0][6:].split(';'))
            if components.get('FREQ') not in {'DAILY', 'WEEKLY', 'MONTHLY', 'YEARLY'}:
                raise ValueError('Unsupported recurrence frequency')
            if 'UNTIL' in components:
                pattern = r'\d{8}' if all_day else r'\d{8}T\d{6}Z'
                if not re.fullmatch(pattern, components['UNTIL']):
                    raise ValueError('Invalid RFC recurrence cutoff')
            if 'UNTIL' in components and 'COUNT' in components:
                raise ValueError('COUNT and UNTIL cannot both be used')
            infinite = not ({'COUNT', 'UNTIL'} & components.keys())
            unbounded |= infinite
            rule = rules[0] if 'WKST' in components else rules[0] + ';WKST=MO'
            starts = rrulestr(rule, dtstart=start)
        else:
            starts = [start]
        metadata = _metadata(event, compare_titles)
        for index, occurrence in enumerate(starts):
            if infinite and occurrence.date() >= horizon:
                break
            if index >= MAX_SLOTS:
                raise ValueError('Recurrence exceeds comparison limit')
            finish = occurrence + duration
            if all_day:
                days = (finish - occurrence).days
                if days > MAX_SLOTS:
                    raise ValueError('All-day span exceeds comparison limit')
                for day in range(days):
                    slots[('date', (occurrence + timedelta(days=day)).date().isoformat(), metadata)] += 1
            else:
                slots[('dateTime', occurrence.astimezone(timezone.utc).isoformat(),
                       finish.astimezone(timezone.utc).isoformat(), metadata)] += 1
            if sum(slots.values()) > MAX_SLOTS:
                raise ValueError('Schedule exceeds comparison limit')
    return slots, unbounded


def schedules_equivalent(actual, expected, *, compare_titles=False):
    """Fail closed on malformed, unsupported, or oversized schedules."""
    if not actual and not expected:
        return True
    if not actual or not expected:
        return False
    try:
        anchor = min(_start(e).date() for e in actual + expected)
        horizon = anchor + relativedelta(years=5)
        got = _expand(actual, horizon, compare_titles)
        wanted = _expand(expected, horizon, compare_titles)
        return bool(got[0]) and bool(wanted[0]) and got == wanted
    except (ValueError, TypeError, KeyError, OverflowError):
        return False
