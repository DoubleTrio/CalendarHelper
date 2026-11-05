#!/bin/sh
set -eu

backend_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cd "$backend_dir"

if [ ! -x .venv/bin/python ]; then
    echo "Backend virtual environment not found. Set it up first:" >&2
    echo "  cd \"$backend_dir\"" >&2
    echo "  python3 -m venv .venv" >&2
    echo "  .venv/bin/python -m pip install -r requirements.txt" >&2
    exit 1
fi

exec .venv/bin/python -m uvicorn main:app --reload "$@"
