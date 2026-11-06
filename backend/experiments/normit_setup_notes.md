# Earlier normit experiment notes

Run these commands from `backend/`. These notes are separate from the FastAPI setup. The current `test.py` is a Gemini experiment, not a normit example: it also needs `google-genai` and `GEMINI_API_KEY`, and running it sends a real model request.

## MacOS

```
python3 -m venv .venv
source .venv/bin/activate
python --version

# There is no PyPI normit package, so install from GitHub
pip install git+https://github.com/clulab/normit.git
python test.py
```

## Windows
```
py -m venv .venv
.venv\Scripts\Activate.ps1
python --version

# There is no PyPI normit package, so install from GitHub
pip install git+https://github.com/clulab/normit.git
python test.py
```