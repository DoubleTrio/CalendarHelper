# Experiments

Run these from `backend/` using its virtual environment:

```sh
.venv/bin/python -m experiments.test_tamu --all
.venv/bin/python -m experiments.test_tamu --sample 10 --seed 42
.venv/bin/python -m experiments.test_tamu --case schedule-033
.venv/bin/python -m unittest experiments.test_text
```

On Windows replace `.venv/bin/python` with `.venv\Scripts\python.exe`.
`--no-clarifications` still requests best guesses; the answer key uses the normal clarification policy.

- `test_tamu.py`: scheduling evaluations using the same `scheduling.py` client and prompts as `/text`.
- `compare_schedule.py`: field comparisons.
- `TextDataset/`: 50 text examples and answer keys.
- `evaluation_runs/`: saved tuning reports and historical script snapshots (not runnable entry points).
- `res.json`, `res2.json`, `results.json`: earlier saved runs.
- `test.py`, `rest.py`: standalone Gemini and TAMUS request experiments.
- `test_images.py`, `test_text.py`: backend checks.
- `ImageDataset/`: image datasets, generators, scraper, and extraction experiments.

The image experiments use `backend.experiments.ImageDataset` imports; run those modules from the repository root. The server and text experiments use the commands above from `backend/`.
