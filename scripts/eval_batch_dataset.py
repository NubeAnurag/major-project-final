#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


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


def _norm_decision(v: str | None) -> str | None:
    if v is None:
        return None
    m = {"Approved": "approve", "Flagged": "escalate", "Rejected": "remove"}
    return m.get(v, v.lower())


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
    totals = {f: 0 for f in fields}
    correct = {f: 0 for f in fields}
    exact = 0
    failures = []
    confusion = Counter()

    for idx, row in enumerate(rows, start=1):
        got = moderate_content_core(row["text"], row.get("platform", "social_media"))
        bad = {}
        for f in fields:
            exp = row.get(f)
            gv = _field_value(got, f)
            if f == "decision":
                exp = _norm_decision(exp)
            totals[f] += 1
            if gv == exp:
                correct[f] += 1
            else:
                bad[f] = {"got": gv, "expected": exp}
                confusion[(f, str(gv), str(exp))] += 1
        if not bad:
            exact += 1
        elif len(failures) < 20:
            failures.append({"index": idx, "text": row["text"], "mismatches": bad})

    report = {
        "dataset_path": str(dataset_path),
        "dataset_size": len(rows),
        "exact_match_accuracy": round(exact / len(rows), 4) if rows else 0.0,
        "field_accuracy": {
            f: round(correct[f] / totals[f], 4) if totals[f] else 0.0 for f in fields
        },
        "counts": {"exact_correct": exact, "total": len(rows)},
        "top_failures": failures,
        "top_confusions": [
            {"field": f, "got": g, "expected": e, "count": n}
            for (f, g, e), n in confusion.most_common(20)
        ],
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=str,
        default=str(ROOT / "data" / "batch1_test.json"),
    )
    args = parser.parse_args()
    report = evaluate(Path(args.dataset))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
