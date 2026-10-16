"""Optional bridge to the normit library (github.com/clulab/normit).

normit does not parse text. It evaluates SCATE-style operator trees, such as
Next(Interval, Repeating(...)), against an anchor. This adapter shows the
integration point: once a parser (rules or an LLM) emits an operator, normit
does the date arithmetic.

The call below follows the example in normit's README. It has NOT been run
against an installed normit yet, so check it first (see tests/test_normit.py).
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Optional


def available() -> bool:
    try:
        import normit.time  # noqa: F401
        return True
    except ImportError:
        return False


def weekday_after(anchor: date, weekday: int) -> Optional[date]:
    """First `weekday` (Monday=0) strictly after the anchor day, via normit."""
    try:
        from normit.time import DAY, WEEK, Interval, Next, Repeating
    except ImportError:
        return None
    expr = Next(Interval.of(anchor.year, anchor.month, anchor.day),
                Repeating(DAY, WEEK, value=weekday))
    # isoformat() returns "start end"; we only need the start.
    return datetime.fromisoformat(expr.isoformat().split()[0]).date()
