"""Evaluate TAMUS models and export spreadsheet-ready CSV files."""

import argparse
import csv
import json
import math
import random
import statistics
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import scheduling
from context import EventContext
from experiments.evaluation.compare_schedule import compare_results
from models import SchedulingResult

MODELS = [
    "protected.gpt-5.6-luna", "protected.Claude Opus 4.8", "protected.llama3.2",
    "protected.gemini-3.1-flash-lite", "protected.Claude-Haiku-4.5",
    "protected.gpt-5.4-mini", "protected.Claude Sonnet 4.6",
]


def constrain_json(payload):
    """Ask the gateway for schema-constrained output, not Markdown-wrapped JSON."""
    schema = SchedulingResult.model_json_schema()
    definitions = schema.pop("$defs", {})
    schema = {"type": "object", "properties": {"expected": schema}, "$defs": definitions}

    def strict(node):
        if isinstance(node, dict):
            # Bedrock's constrained decoder supports a subset of JSON Schema.
            # Keep these value/length limits in our existing local validator.
            for keyword in ("default", "minItems", "maxItems", "minLength", "maxLength", "minimum", "maximum", "format"):
                node.pop(keyword, None)
            if node.get("type") == "object":
                node["additionalProperties"] = False
                node["required"] = list(node.get("properties", {}))
            for child in node.values():
                strict(child)
        elif isinstance(node, list):
            for child in node:
                strict(child)
    strict(schema)
    payload["response_format"] = {"type": "json_schema", "json_schema": {
        "name": "scheduling_response", "strict": True, "schema": schema}}
    payload["messages"][0]["content"] += (
        '\nOUTPUT REQUIREMENT: Return exactly one JSON object with an "expected" key. '
        'Start with { and end with }. No Markdown, code fences, explanations, or text outside JSON. '
        'The entire response must parse directly with json.loads. Follow the supplied JSON schema.\n')
    return payload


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


def evaluate(cases, models, repeats, prices, output, resume=False):
    output.mkdir(parents=True, exist_ok=resume)
    if resume and (output / "dataset.json").exists():
        if json.loads((output / "dataset.json").read_text()) != cases:
            raise ValueError("Cannot resume with a changed dataset")
    (output / "dataset.json").write_text(json.dumps(cases, indent=2, ensure_ascii=False))
    (output / "scheduling_prompt.txt").write_text(scheduling.SYSTEM_PROMPT)
    (output / "input_safety_prompt.txt").write_text(scheduling.INPUT_SAFETY_PROMPT)
    if "protected.Claude-Haiku-4.5" in models:
        settings = constrain_json({"messages": [{"role": "system", "content": ""}]})
        (output / "haiku_json_settings.json").write_text(json.dumps(settings, indent=2))
    metadata = json.loads((Path(__file__).parent / "model_metadata.json").read_text())
    details, summaries, mismatches, raw = [], [], [], []
    completed = {}
    if resume and (output / "results.jsonl").exists():
        for line in (output / "results.jsonl").read_text().splitlines():
            record = json.loads(line)
            completed[(record["model"], record["repeat"], record["case_id"])] = record
    original_request = scheduling.send_request
    for model in models:
        price = prices.get(model, {})
        price_columns = dict(input_price_usd_per_million=price.get("input_per_million", ""),
                             output_price_usd_per_million=price.get("output_per_million", ""))
        model_rows, fields = [], Counter()
        for repeat in range(1, repeats + 1):
            for case in cases:
                previous = completed.get((model, repeat, case["id"]))
                if previous:
                    row = {key: value for key, value in previous.items()
                           if key not in {"context", "expected", "prediction", "completion"}}
                    row.setdefault("strict_json", False)
                    details.append(row)
                    model_rows.append(row)
                    for diff in json.loads(row["differences"] or "[]"):
                        fields[diff["field"]] += 1
                    continue
                completion = {}
                request_seconds = 0

                def capture_request(*args, **kwargs):
                    nonlocal request_seconds
                    if model == "protected.Claude-Haiku-4.5":
                        args = (args[0], constrain_json(args[1]), *args[2:])
                    request_started = time.perf_counter()
                    try:
                        response = original_request(*args, **kwargs)
                        completion.update(response)
                        return response
                    finally:
                        request_seconds += time.perf_counter() - request_started

                row = dict(model=model, **price_columns, repeat=repeat, case_id=case["id"],
                           text=case["text"], outcome="error", seconds=0,
                           false_event_case="", missed_event_count="",
                           input_tokens="", output_tokens="", estimated_cost_usd="",
                           differences="", error="")
                row["strict_json"] = model == "protected.Claude-Haiku-4.5"
                prediction = None
                started = time.perf_counter()
                pipeline_seconds = None
                try:
                    # Capture usage even when the returned content fails validation.
                    with patch.object(scheduling, "send_request", capture_request):
                        prediction = scheduling.schedule(case["text"],
                            EventContext(**case["context"]), model)
                    pipeline_seconds = time.perf_counter() - started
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
                row["seconds"] = request_seconds
                row["pipeline_seconds"] = pipeline_seconds if pipeline_seconds is not None else time.perf_counter() - started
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
                print(f"{model} / {case['id']} / run {repeat}: {row['outcome']} ({row['seconds']:.2f}s)", flush=True)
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
            total_seconds=sum(r["pipeline_seconds"] for r in model_rows),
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
    parser.add_argument("--workers", type=int, default=1, help="Independent model processes (1–3); requests within each model stay sequential")
    parser.add_argument("--resume", action="store_true", help="Reuse saved attempts without making duplicate requests")
    parser.add_argument("--prices", type=Path,
                        default=Path(__file__).parent / "model_metadata.json",
                        help="Optional price overrides in USD per million tokens; defaults to model_metadata.json")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "evaluation_runs" /
                        datetime.now(timezone.utc).strftime("models-%Y%m%dT%H%M%S%fZ"))
    args = parser.parse_args()
    cases = json.loads(args.dataset.read_text())
    if not cases or args.repeats < 1 or not 1 <= args.workers <= 3:
        parser.error("Use a nonempty dataset, --repeats >= 1, and --workers between 1 and 3")
    if args.sample is not None:
        if not 1 <= args.sample <= len(cases):
            parser.error(f"--sample must be between 1 and {len(cases)}")
        cases = random.Random(args.seed).sample(cases, args.sample)
    prices = json.loads(args.prices.read_text())
    if args.workers == 1:
        evaluate(cases, args.models, args.repeats, prices, args.output, args.resume)
    else:
        # Processes isolate the request-capture patch used for timing and usage.
        args.output.mkdir(parents=True, exist_ok=args.resume)
        parts = [args.output / f"model-{index + 1}" for index in range(len(args.models))]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(evaluate, cases, [model], args.repeats, prices, part, args.resume)
                       for model, part in zip(args.models, parts)]
            for future in futures:
                future.result()
        for filename in ("summary.csv", "cases.csv", "mismatches.csv"):
            rows = []
            for part in parts:
                if (part / filename).exists():
                    with (part / filename).open(encoding="utf-8-sig") as stream:
                        rows.extend(csv.DictReader(stream))
            if rows:
                write_csv(args.output / filename, rows)
        with (args.output / "results.jsonl").open("w") as stream:
            for part in parts:
                stream.write((part / "results.jsonl").read_text())
        for filename in ("dataset.json", "scheduling_prompt.txt", "input_safety_prompt.txt"):
            (args.output / filename).write_text((parts[0] / filename).read_text())
    (args.output / "config.json").write_text(json.dumps(dict(models=args.models,
        dataset=str(args.dataset.resolve()), case_ids=[c["id"] for c in cases],
        repeats=args.repeats, workers=args.workers, seed=args.seed, prices=prices,
        timing_note="seconds measures each HTTP request; pipeline_seconds includes local preparation/validation, excludes scoring. Concurrent model workers may experience gateway contention.",
        strict_json_models=["protected.Claude-Haiku-4.5"],
        strict_json_note="Haiku receives response_format=json_schema with strict=true plus an explicit JSON-only instruction. Other models retain the original request format.",
        price_source=str(args.prices.resolve()),
        cost_note="Flat-rate estimates using supplied USD prices per million tokens; excludes discounts and gateway fees."), indent=2))
    print(f"Saved reports to {args.output}")


if __name__ == "__main__":
    main()
