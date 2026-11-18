"""Evaluate TAMUS models and export spreadsheet-ready CSV files."""

import argparse
import csv
import json
import math
import random
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import scheduling
from context import EventContext
from experiments.evaluation.compare_schedule import compare_results

MODELS = [
    "protected.gpt-5.6-luna", "protected.Claude Opus 4.8", "protected.llama3.2",
    "protected.gemini-3.1-flash-lite", "protected.Claude-Haiku-4.5",
    "protected.gpt-5.4-mini", "protected.Claude Sonnet 4.6",
]


def write_csv(path, rows):
    # BOM makes Unicode readable in Excel. Treat all model-generated text as text,
    # including strings Excel might otherwise execute as formulas.
    metadata = json.loads((Path(__file__).parent / "model_metadata.json").read_text())
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            row = dict(row)
            row["model"] = metadata.get(row["model"], {}).get("display_name", row["model"])
            writer.writerow({key: "'" + value if isinstance(value, str) and
                             value.lstrip().startswith(("=", "+", "-", "@")) else value
                             for key, value in row.items()})


def evaluate(cases, models, repeats, prices, output):
    output.mkdir(parents=True, exist_ok=False)
    metadata = json.loads((Path(__file__).parent / "model_metadata.json").read_text())
    details, summaries, mismatches, raw = [], [], [], []
    original_request = scheduling.send_request
    for model in models:
        price = prices.get(model, {})
        price_columns = dict(input_price_usd_per_million=price.get("input_per_million", ""),
                             output_price_usd_per_million=price.get("output_per_million", ""))
        model_rows, fields = [], Counter()
        model_started = time.perf_counter()
        for repeat in range(1, repeats + 1):
            for case in cases:
                completion = {}

                def capture_request(*args, **kwargs):
                    response = original_request(*args, **kwargs)
                    completion.update(response)
                    return response

                row = dict(model=model, **price_columns, repeat=repeat, case_id=case["id"],
                           text=case["text"], outcome="error", seconds=0,
                           false_event_case="", missed_event_count="",
                           input_tokens="", output_tokens="", estimated_cost_usd="",
                           differences="", error="")
                prediction = None
                started = time.perf_counter()
                try:
                    # Capture usage even when the returned content fails validation.
                    with patch.object(scheduling, "send_request", capture_request):
                        prediction = scheduling.schedule(case["text"],
                            EventContext(**case["context"]), model)
                    comparison = compare_results(prediction, case)
                    row["outcome"] = "match" if comparison["match"] else "mismatch"
                    got, wanted = prediction["expected"]["events"], case["expected"]["events"]
                    row["false_event_case"] = int(bool(got) and not wanted)
                    # Count shortfalls only; incorrect dates/titles are field mismatches.
                    row["missed_event_count"] = max(0, len(wanted) - len(got))
                    row["differences"] = json.dumps(comparison["differences"], ensure_ascii=False)
                    for diff in comparison["differences"]:
                        fields[diff["field"]] += 1
                except Exception as error:
                    row["error"] = str(error)
                row["seconds"] = time.perf_counter() - started
                usage = completion.get("usage") or {}
                row["input_tokens"] = usage.get("prompt_tokens", "")
                row["output_tokens"] = usage.get("completion_tokens", "")
                if price and all(isinstance(row[k], int) for k in ("input_tokens", "output_tokens")):
                    row["estimated_cost_usd"] = (row["input_tokens"] * price["input_per_million"] +
                        row["output_tokens"] * price["output_per_million"]) / 1_000_000
                details.append(row)
                model_rows.append(row)
                raw.append(dict(**row, context=case["context"], expected=case["expected"],
                                prediction=prediction, completion=completion))
                # Preserve completed work if interrupted during later requests.
                with (output / "results.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(raw[-1], ensure_ascii=False) + "\n")
                print(f"{model} / {case['id']} / run {repeat}: {row['outcome']} ({row['seconds']:.2f}s)")
        timings = sorted(row["seconds"] for row in model_rows)
        counts = Counter(row["outcome"] for row in model_rows)
        usage_rows = [r for r in model_rows if isinstance(r["input_tokens"], int) and
                      isinstance(r["output_tokens"], int)]
        cost_rows = [r for r in model_rows if isinstance(r["estimated_cost_usd"], (int, float))]
        model_metadata = {key: metadata.get(model, {}).get(key, "") for key in
                          ("provider", "model_family", "release_date", "release_source")}
        summaries.append(dict(model=model, **model_metadata, **price_columns, requests=len(model_rows), matches=counts["match"],
            mismatches=counts["mismatch"], errors=counts["error"],
            correctness_percent=100 * counts["match"] / len(model_rows),
            total_seconds=time.perf_counter() - model_started,
            average_seconds=statistics.mean(timings), median_seconds=statistics.median(timings),
            p95_seconds=timings[math.ceil(.95 * len(timings)) - 1],
            false_event_cases=sum(r["false_event_case"] for r in model_rows if r["false_event_case"] != ""),
            missed_event_count=sum(r["missed_event_count"] for r in model_rows if r["missed_event_count"] != ""),
            event_metrics_requests=counts["match"] + counts["mismatch"],
            usage_requests=len(usage_rows), input_tokens=sum(r["input_tokens"] for r in usage_rows) if usage_rows else "",
            output_tokens=sum(r["output_tokens"] for r in usage_rows) if usage_rows else "",
            costed_requests=len(cost_rows), estimated_cost_usd=sum(r["estimated_cost_usd"] for r in cost_rows) if cost_rows else ""))
        mismatches.extend(dict(model=model, **price_columns, field=field, occurrences=count) for field, count in fields.items())
        write_csv(output / "summary.csv", summaries)
        write_csv(output / "cases.csv", details)
        if mismatches:
            write_csv(output / "mismatches.csv", mismatches)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--dataset", type=Path, default=Path(__file__).resolve().parents[1] / "TextDataset/scheduling.json")
    parser.add_argument("--sample", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--prices", type=Path,
                        default=Path(__file__).parent / "model_metadata.json",
                        help="Optional price overrides in USD per million tokens; defaults to model_metadata.json")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "evaluation_runs" /
                        datetime.now(timezone.utc).strftime("models-%Y%m%dT%H%M%S%fZ"))
    args = parser.parse_args()
    cases = json.loads(args.dataset.read_text())
    if not cases or args.repeats < 1:
        parser.error("Use a nonempty dataset and --repeats >= 1")
    if args.sample is not None:
        if not 1 <= args.sample <= len(cases):
            parser.error(f"--sample must be between 1 and {len(cases)}")
        cases = random.Random(args.seed).sample(cases, args.sample)
    prices = json.loads(args.prices.read_text())
    evaluate(cases, args.models, args.repeats, prices, args.output)
    (args.output / "config.json").write_text(json.dumps(dict(models=args.models,
        dataset=str(args.dataset.resolve()), case_ids=[c["id"] for c in cases],
        repeats=args.repeats, seed=args.seed, prices=prices,
        price_source=str(args.prices.resolve()),
        cost_note="Flat-rate estimates using supplied USD prices per million tokens; excludes discounts and gateway fees."), indent=2))
    print(f"Saved reports to {args.output}")


if __name__ == "__main__":
    main()
