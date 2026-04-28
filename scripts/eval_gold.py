#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DATASET_PATH = ROOT / "data" / "gold_eval.json"


def _field_value(result: dict, field: str):
    if field == "decision":
        return result.get("decision")
    if field == "safety_status":
        return (result.get("safety") or {}).get("status")
    if field == "safety_category":
        return (result.get("safety") or {}).get("category")
    if field == "severity_label":
        return result.get("severity_label")
    if field == "intent":
        return result.get("intent")
    if field == "sentiment_label":
        return (result.get("sentiment") or {}).get("label")
    if field == "sentiment_subcategory":
        return (result.get("sentiment") or {}).get("subcategory")
    return None


def evaluate(dataset_path: Path) -> dict:
    from server.moderation_core import moderate_content_core

    rows = json.loads(dataset_path.read_text(encoding="utf-8"))
    fields = [
        "decision",
        "safety_status",
        "safety_category",
        "severity_label",
        "intent",
        "sentiment_label",
        "sentiment_subcategory",
    ]
    hard_safety_fields = ["decision", "safety_status", "safety_category", "severity_label"]

    totals = {k: 0 for k in fields}
    correct = {k: 0 for k in fields}
    exact = 0
    hard_safety_exact = 0
    failures = []

    for idx, row in enumerate(rows, start=1):
        content = row.get("content", "")
        platform = row.get("platform", "social_media")
        expected = row.get("expected") or {}
        got = moderate_content_core(content, platform)

        mismatches = {}
        for f in fields:
            exp = expected.get(f)
            if exp is None:
                continue
            totals[f] += 1
            gv = _field_value(got, f)
            if gv == exp:
                correct[f] += 1
            else:
                mismatches[f] = {"got": gv, "expected": exp}

        if not mismatches:
            exact += 1
        else:
            failures.append({"index": idx, "content": content, "mismatches": mismatches})

        hard_bad = False
        for f in hard_safety_fields:
            exp = expected.get(f)
            if exp is None:
                continue
            if _field_value(got, f) != exp:
                hard_bad = True
                break
        if not hard_bad:
            hard_safety_exact += 1

    total_rows = len(rows)
    field_accuracy = {
        k: (round(correct[k] / totals[k], 4) if totals[k] else None) for k in fields
    }
    return {
        "dataset_size": total_rows,
        "exact_match_accuracy": round(exact / total_rows, 4) if total_rows else 0.0,
        "hard_safety_accuracy": round(hard_safety_exact / total_rows, 4) if total_rows else 0.0,
        "field_accuracy": field_accuracy,
        "counts": {
            "exact_match_correct": exact,
            "hard_safety_correct": hard_safety_exact,
            "total_rows": total_rows,
        },
        "top_failures": failures[:20],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate moderation runtime against gold dataset")
    parser.add_argument(
        "--dataset",
        type=str,
        default=str(DATASET_PATH),
        help="Path to gold eval json file",
    )
    args = parser.parse_args()
    report = evaluate(Path(args.dataset))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
