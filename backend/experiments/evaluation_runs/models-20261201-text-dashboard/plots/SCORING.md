# Text evaluation scoring

- Overall accuracy: average of each prompt’s applicable field scores, then average across prompts.
- Exact scheduling match: all applicable plotted fields score 1 for that prompt. The original comparator results remain in the run's summary.csv.
- Titles (summary), descriptions, temporal windows, and clarification wording/presence are excluded from dashboard scoring. Status is still scored.
- Location: case/whitespace-normalized SequenceMatcher character similarity (not semantic accuracy).
- Structured fields: exact after timestamp normalization, recurrence component ordering, and reminder ordering.
- Optional fields absent on both sides are not scored; populated fields on missing/extra events score zero.
- Invalid JSON/schema/API failures score zero.
- Equivalent schedules are accepted by expanding their dates/times and comparing settings, regardless of RRULE spelling or event grouping. All-day spans compare covered days, retaining duplicate coverage. Otherwise field differences use input order.
- Finite schedules expand completely up to 2,000 slots. Unbounded schedules compare a shared five-year horizon and must be unbounded on both sides; this is not proof of equivalence forever. Unsupported/malformed rules never receive equivalence credit.
- Assumptions, tags, and context echoes are not ground-truth event fields and are excluded.
- Request seconds: wall time around the HTTP call, including network/gateway; not provider-only generation time.
- pipeline_seconds: prompt preparation + request + JSON parsing/schema validation, excluding comparison/reporting.
- Failed attempts retain their elapsed request time. No automatic retries are added by this evaluator.
- Costs use saved provider token counts and supplied flat prices. Hatched bars show a lower-bound estimate from known usage; unknown usage is not treated as free. The complete-coverage cost column stays blank when coverage is incomplete.
- Haiku uses a strict JSON Schema request plus a JSON-only instruction, as requested. Other models use the original prompt-only format.
