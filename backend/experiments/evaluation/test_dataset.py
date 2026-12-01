import argparse
import json
import random
import sys
from pathlib import Path

from context import EventContext
from scheduling import DEFAULT_MODEL, schedule, send_request
from experiments.evaluation.runner import run_cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="?", help="Scheduling message")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--case", help="Dataset ID to run and compare, e.g. schedule-033")
    selection.add_argument("--all", action="store_true", help="Evaluate every dataset case")
    selection.add_argument("--sample", type=int, help="Evaluate N randomly selected distinct cases")
    parser.add_argument("--no-clarifications", action="store_true", help="Propose best guesses with assumptions instead of questions")
    parser.add_argument("--seed", type=int, help="Repeat a random sample with the same seed")
    parser.add_argument("--list-models", action="store_true", help="Check key access and show available model IDs")
    parser.add_argument("--reference-time", help="ISO datetime with Z or UTC offset")
    parser.add_argument("--time-zone", help="IANA timezone, e.g. America/Chicago")
    parser.add_argument("--id", default="prediction-001", help="Record ID for the output")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model ID from TAMUS /api/models")
    args = parser.parse_args()
    if args.list_models:
        print(json.dumps(send_request("/api/models"), indent=2))
        return
    if args.case or args.all or args.sample is not None:
        if args.text or args.reference_time or args.time_zone:
            parser.error("Dataset runs use dataset text and context; omit those arguments")
        dataset = json.loads((Path(__file__).resolve().parents[1] / "TextDataset" / "scheduling.json").read_text())
        if args.case:
            examples = [row for row in dataset if row["id"] == args.case]
            if not examples:
                parser.error(f"Unknown dataset ID: {args.case}")
        elif args.sample is not None:
            if not 1 <= args.sample <= len(dataset):
                parser.error(f"--sample must be between 1 and {len(dataset)}")
            examples = random.Random(args.seed).sample(dataset, args.sample)
        else:
            examples = dataset
        report = run_cases(examples, args.model, no_clarifications=args.no_clarifications)
        report["seed"] = args.seed
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return
    if not args.text or not args.reference_time or not args.time_zone:
        parser.error("text, --reference-time, and --time-zone are required for scheduling")
    if not args.text.strip():
        parser.error("text must not be blank")
    context = EventContext(referenceTime=args.reference_time, timeZone=args.time_zone)
    # Example: tomorrow relative to Nov 6, 10 a.m. Chicago means Nov 7.
    result = {"id": args.id, **schedule(args.text, context, args.model, no_clarifications=args.no_clarifications)}
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Scheduling failed: {error}", file=sys.stderr)
        sys.exit(1)
