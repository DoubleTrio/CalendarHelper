"""Compare scheduling fields, ignoring metadata and explanation wording."""

from datetime import datetime, timezone
from .schedule_equivalence import schedules_equivalent


def compare_results(actual: dict, expected: dict, *, compare_titles: bool = False) -> dict:
    """Accept full dataset records or their `expected` objects.

    Equivalent calendar coverage/settings pass despite different recurrence
    rules or event grouping. Otherwise, report the original field differences.
    Titles are optional because harmless paraphrases should not fail time checks.
    """
    actual = actual.get("expected", actual)
    expected = expected.get("expected", expected)
    differences = []

    def check(path, got, wanted):
        if got != wanted:
            differences.append({"field": path, "expected": wanted, "actual": got})

    def boundary(value):
        if not isinstance(value, dict):
            return value
        result = dict(value)
        # Equivalent UTC and local-offset spellings represent the same instant.
        for key in ("dateTime", "start", "end"):
            if isinstance(result.get(key), str):
                try:
                    parsed = datetime.fromisoformat(result[key].replace("Z", "+00:00"))
                    if parsed.tzinfo:
                        result[key] = parsed.astimezone(timezone.utc).isoformat()
                except ValueError:
                    pass  # Leave malformed timestamps visible as mismatches.
        return result

    def recurrence(event):
        rules = event.get("recurrence", [])
        return sorted(
            "RRULE:" + ";".join(sorted(rule[6:].split(";")))
            if rule.startswith("RRULE:") else rule
            for rule in rules
        )

    check("status", actual.get("status"), expected.get("status"))
    got_events = actual.get("events", [])
    wanted_events = expected.get("events", [])
    if schedules_equivalent(got_events, wanted_events, compare_titles=compare_titles):
        got_events = wanted_events
    check("events.length", len(got_events), len(wanted_events))
    for index, (got, wanted) in enumerate(zip(got_events, wanted_events)):
        fields = ["start", "end", "location", "reminders"]
        if compare_titles:
            fields.append("summary")
        for field in fields:
            check(f"events[{index}].{field}", boundary(got.get(field)), boundary(wanted.get(field)))
        check(f"events[{index}].recurrence", recurrence(got), recurrence(wanted))
    check("temporalWindow", boundary(actual.get("temporalWindow")), boundary(expected.get("temporalWindow")))
    # Wording may vary, but failing to ask any clarification is significant.
    check("has_clarifications", bool(actual.get("clarifications")), bool(expected.get("clarifications")))
    return {"match": not differences, "differences": differences}
