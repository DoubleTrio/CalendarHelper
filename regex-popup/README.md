# Calendar Helper

Browser extension + FastAPI backend that turns typed text (and later, flyer
images) into a calendar event: `.ics` download or a prefilled Google Calendar
event.

```
extension/  popup UI (Manifest V3, Firefox + Chrome)
backend/    FastAPI app, rule-based time parser, .ics writer, tests
```

## Run the backend

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -t . -v     # or: pytest
uvicorn app.main:app --reload --port 8000
```

The core modules (`timeparse`, `extract`, `ics`) use only the standard library,
so the tests run even before you install anything. The API tests are skipped
until `fastapi` and `httpx` are installed.

## Load the extension

- **Firefox:** open `about:debugging`, choose *This Firefox*, *Load Temporary
  Add-on*, and pick `extension/manifest.json`. In Firefox MV3, host permissions
  may need to be granted by hand (`about:addons`, the extension's Permissions
  tab). The backend allows CORS, so requests should work either way.
- **Chrome:** open `chrome://extensions`, turn on Developer mode, *Load
  unpacked*, and pick the `extension/` folder. Chrome may warn about the
  `browser_specific_settings` key; it can be ignored.

Then run the backend, open the popup, type
`meeting next week on monday at 2`, and click *Create draft*.

## How it works

1. `POST /parse-text` runs `extract_draft`, which calls `timeparse.parse_when`.
2. Every guess becomes a flag. `ask` flags highlight the field in amber so the
   user confirms it; `info` flags are shown but don't block.
3. The popup lets the user edit every field, then `POST /export/ics` returns the
   file, or the popup opens a Google Calendar template URL (no OAuth needed).

## Status

| Piece | State |
|---|---|
| Rule-based date/time/recurrence baseline | Working, 18 tests |
| `.ics` writer | Working (floating local times, no VTIMEZONE) |
| Popup UI | Written; not yet loaded in a real browser |
| FastAPI endpoints | Written; not yet run (fastapi wasn't installed where this was built) |
| `normit_adapter.py` | Written from normit's README; not yet run against normit |
| Flyer/image input | `/parse-image` returns 501; popup paste is wired |
| LLM field extraction | Not started (plugs in at `extract.py`) |

TODO: 
- Need to add LLM for more exact parsing of times/title/description & ambiguity handling
- Need to add image handling (right now only accepting text input)
