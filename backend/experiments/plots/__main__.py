"""Generate the four-panel text evaluation report from a saved run."""

import argparse
from pathlib import Path

from .charts import create_plots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, help="Path to summary.csv; defaults to the latest evaluation")
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument("--dashboard", action="store_true", help="Create the four-panel text report (default)")
    layout.add_argument("--legacy", action="store_true", help="Create the older individual charts and tables")
    args = parser.parse_args()
    if args.summary is None:
        runs = Path(__file__).resolve().parents[1] / "evaluation_runs"
        summaries = sorted(runs.glob("models-*/summary.csv"))
        if not summaries:
            parser.error("No evaluation summary found; supply --summary")
        args.summary = summaries[-1]
    if not args.legacy:
        from .dashboard import create_dashboard
        print(create_dashboard(args.summary.parent))
    else:
        print(create_plots(args.summary))


if __name__ == "__main__":
    main()
