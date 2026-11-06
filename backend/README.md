# Run the backend


**macOS / Linux**

```sh
cd backend
python3 -m venv .venv                # First setup only
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload
```

**Windows (PowerShell)**

```powershell
cd backend
py -m venv .venv                    # First setup only
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload
```

Server: [http://127.0.0.1:8000](http://127.0.0.1:8000)  
API docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

`backend/.env` is loaded automatically (existing environment variables take precedence):

```text
TAMUS_AI_CHAT_API_KEY=your_key_here
```

Optional settings: `TAMUS_AI_CHAT_API_ENDPOINT` and `TAMUS_AI_CHAT_MODEL` (default `protected.gemini-3.1-flash-lite`). Keep `.env` out of Git.

`POST /text` accepts `text`, `referenceTime` (UTC ISO datetime from JavaScript), and `timeZone` (IANA name). It returns scheduling JSON with `status`, `events`, `assumptions`, `clarifications`, and optional `temporalWindow`. It does not create calendar events. Provider failures or invalid model output return HTTP 502; timeouts return 504. Run experiments with the commands in [experiments/README.md](experiments/README.md).
