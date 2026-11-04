# Run the backend

From the repository root:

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
