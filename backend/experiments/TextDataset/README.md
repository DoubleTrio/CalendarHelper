# Text scheduling ground truth

`scheduling.json` contains 50 hand-authored scheduling examples for testing text extraction. This is a small synthetic dataset, not a trained parser or a production database. No server or Google API calls are made.

Each record has:

- `text`: the user's original scheduling message.
- `context`: fixed `referenceTime` (an instant with an offset) and IANA `timeZone`, matching the extension's request fields.
- `tags`: coverage categories for selecting test cases.
- `expected`: `status`, `events`, optional nonstandard `assumptions`, and clarification questions.

`ready` examples contain minimal Google event bodies: `summary`, `start`, `end`, optional `location`, and optional `recurrence`. All-day events use `date`; timed events use `dateTime` with an offset and `timeZone`. The recurrence describes the series, while start/end describe its first occurrence. Do not include Google-generated IDs or metadata in extraction targets.

## Interpretation policy

These are dataset conventions, not universal interpretations of natural language:

- Resolve relative expressions using the supplied reference instant converted to the supplied timezone. Never use the machine's current date or timezone.
- “Tomorrow” advances the local calendar date. “In 8 hours” adds eight elapsed hours on the UTC timeline, then converts back to local time. These differ across daylight saving changes; paired examples cover this.
- An unqualified weekday means its next future occurrence at the specified time. Explicit dates and “today” are preserved even when in the past.
- Missing durations default to 60 elapsed minutes. This is a built-in scheduling policy; no separate assumption or review status is required.
- A recurrence without an explicit start begins at its next future occurrence; without an explicit end it continues indefinitely. Explicit recurrence start dates anchor the series, including every-other-week rules. Weekly wall-clock times remain local across DST.
- Event ends are exclusive. An all-day event covering November 12–14 ends on November 15. Recurrence UNTIL is inclusive and uses UTC for timed events in this dataset.
- Broad time-of-day expressions preserve a separate `expected.temporalWindow` with exclusive end. Normit defines morning as 06:00–12:00, afternoon as 12:00–18:00, evening as 18:00–00:00, and night as 00:00–06:00. Our scheduling policy proposes the midpoint: 09:00, 15:00, 21:00, or 03:00 respectively. These midpoint choices are our defaults, not Normit predictions. Noon schedules at 12:00; Normit's one-minute noon interval does not set the event duration.
- Best guesses use `status: ready` under application defaults. Missing AM/PM uses activity context: daytime meetings and food deliveries at 2 default to 14:00. Never select PM solely because AM has passed. Routine defaults need no assumption entry; optional assumptions describe unusual interpretations. The answer key represents application policy, not a uniquely implied reading.
- `temporalWindow` is extraction metadata outside the Google event body. The event occupies its default or stated duration, not the entire broad window. For a recurring event, the window would describe only its first occurrence.
- “Night” in everyday language can differ from Normit's meteorological definition. The night example records that unusual interpretation in assumptions; it is not a universal reading of the phrase.
- Ambiguous numeric dates, invalid dates, reversed ranges, nonexistent local times, and duplicated DST times still use `needs_clarification` with no event to submit. A safe unique instant cannot be determined for those examples.
- Titles are concise human-authored labels. Evaluate temporal fields separately from harmless title paraphrases. Clarification wording can vary; evaluate whether the missing information was requested rather than exact string equality.

When `--no-clarifications` is enabled, the prompt requests best guesses with `ready` and no questions. If no coherent event can be produced, the script reports an extraction error rather than labeling an empty result ready.

## Natural language coverage

Examples include polite requests, reminders, abbreviations such as “tmrw”, errands with locations, relative minutes/hours, anchored phrases such as “three days before Christmas”, first/last calendar occurrences, and multi-weekday or every-other-week recurrences. A reminder request here becomes a calendar event; it does not imply a notification configuration. People mentioned in text remain in the title, without fabricated attendee emails.

Read the JSON in Python:

```python
import json
from pathlib import Path

examples = json.loads(Path("experiments/TextDataset/scheduling.json").read_text())
for example in examples:
    print(example["text"], example["context"], example["expected"])
```

Run this from `backend/`. Feed only `text` and `context` to the model; reserve `expected` as the answer key. These examples are a starter evaluation set; keep a separate held-out set if using any of them for prompt examples or training.

Inspired by Normit's interval, shift, repeating, and selection concepts; Normit is not installed or executed by this dataset. The expected fields follow Google Calendar's event representation:

- [Normit temporal operators](https://normit.readthedocs.io/en/latest/time.html)
- [Google Calendar event resource](https://developers.google.com/workspace/calendar/api/v3/reference/events)
