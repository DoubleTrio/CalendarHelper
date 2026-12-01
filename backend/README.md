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
$env:TAMUS_AI_CHAT_API_KEY = "YOUR_API_KEY_HERE"
$env:TAMUS_AI_CHAT_API_ENDPOINT = "https://chat-api.tamu.ai"
py -m venv .venv                    # First setup only
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload
```

Server: [http://127.0.0.1:8000](http://127.0.0.1:8000)  
API docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

[Create a TAMUS API key](https://docs.tamus.ai/docs/prod/api-tool/create-and-test-api-key/), then save it in `backend/.env`

```text
TAMUS_AI_CHAT_API_KEY=your_key_here
```

Optional settings: `TAMUS_AI_CHAT_API_ENDPOINT` and `TAMUS_AI_CHAT_MODEL` (default `protected.gemini-3.1-flash-lite`).
