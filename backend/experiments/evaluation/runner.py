"""Shared execution and reporting for model evaluation suites."""

import sys
import time
from collections import Counter

from context import EventContext
from scheduling import schedule
from experiments.evaluation.compare_schedule import compare_results

def run_cases(examples: list, model: str, *, no_clarifications: bool = False, compare=compare_results) -> dict:
    """Run sequentially; a failed case is reported without losing other results."""
    results = []
    started = time.perf_counter()
    for index, example in enumerate(examples, 1):
        case_started = time.perf_counter()
        item = {"id": example["id"], "text": example["text"]}
        try:
            prediction = schedule(example["text"], EventContext(**example["context"]), model,
                                  no_clarifications=no_clarifications)
            comparison = compare(prediction, example)
            item.update(result=prediction, comparison=comparison,
                        outcome="match" if comparison["match"] else "mismatch")
        except Exception as error:
            item.update(outcome="error", error=str(error))
        item["seconds"] = round(time.perf_counter() - case_started, 3)
        results.append(item)
        print(f"[{index}/{len(examples)}] {item['id']}: {item['outcome']} ({item['seconds']:.2f}s)",
              file=sys.stderr, flush=True)
    counts = Counter(item["outcome"] for item in results)
    fields = Counter(diff["field"] for item in results
                     for diff in item.get("comparison", {}).get("differences", []))
    total = len(results)
    return {
        "model": model,
        "no_clarifications": no_clarifications,
        "comparison_note": "The answer key retains its original clarification policy; forced guesses may mismatch." if no_clarifications else None,
        "summary": {
            "total": total,
            "matches": counts["match"], "mismatches": counts["mismatch"], "errors": counts["error"],
            "match_percent": round(100 * counts["match"] / total, 2) if total else 0,
            "total_seconds": round(time.perf_counter() - started, 3),
            "mean_case_seconds": round(sum(item["seconds"] for item in results) / total, 3) if total else 0,
            "mismatched_fields": dict(fields.most_common()),
        },
        "cases": results,
    }

