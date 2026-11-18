"""Generate charts and tables from a saved evaluation summary."""

import argparse
from pathlib import Path

from .charts import create_plots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, help="Path to summary.csv; defaults to the latest evaluation")
    args = parser.parse_args()
    if args.summary is None:
        runs = Path(__file__).resolve().parents[1] / "evaluation_runs"
        summaries = sorted(runs.glob("models-*/summary.csv"))
        if not summaries:
            parser.error("No evaluation summary found; supply --summary")
        args.summary = summaries[-1]
    print(create_plots(args.summary))


if __name__ == "__main__":
    main()
