#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.eval_batch_dataset import evaluate as eval_dataset  # noqa: E402
from server import lora_pipeline  # noqa: E402


def _map_decision(v: str) -> str:
    m = {"approved": "approve", "flagged": "escalate", "rejected": "remove"}
    return m.get((v or "").strip().lower(), "approve")


def _reason_from_safety_category(cat: str) -> str:
    cat = (cat or "").strip().lower()
    if "hate" in cat:
        return "hate_speech"
    if "harassment" in cat or "bullying" in cat:
        return "harassment"
    if "threat" in cat or "violence" in cat or "graphic" in cat or "extremism" in cat:
        return "violence"
    if "self-harm" in cat or "suicide" in cat or "emotional distress" in cat:
        return "self_harm"
    if "sexual" in cat or "suggestive" in cat:
        return "sexual_content"
    if "illegal" in cat or "scam" in cat:
        return "spam"
    return "clean"


def _severity_small(v: str) -> str:
    m = {"none": "low", "low": "low", "medium": "medium", "high": "high", "critical": "high"}
    return m.get((v or "").strip().lower(), "low")


def append_batch_train_rows(batch_train_path: Path) -> int:
    rows = json.loads(batch_train_path.read_text(encoding="utf-8"))
    added = 0
    for row in rows:
        safety = {"status": row["safety_status"], "category": row["safety_category"]}
        sentiment = {
            "label": row["sentiment_label"],
            "subcategory": row["sentiment_subcategory"],
        }
        expected = {
            "decision": _map_decision(row["decision"]),
            "safety_status": row["safety_status"],
            "safety_category": row["safety_category"],
            "severity_label": row["severity_label"],
            "intent": row["intent"],
            "sentiment_label": row["sentiment_label"],
            "sentiment_subcategory": row["sentiment_subcategory"],
        }
        feedback_row = {
            "post_id": f"batch-{uuid.uuid4().hex[:8]}",
            "platform": "social_media",
            "content": row["text"],
            "decision": _map_decision(row["decision"]),
            "reason_code": _reason_from_safety_category(row["safety_category"]),
            "severity": _severity_small(row["severity_label"]),
            "confidence": 0.95,
            "explanation": "batch supervised sample",
            "model": "batch_supervision",
            "rating": 9,
            "comment": "batch-supervised training row",
            "recommendations": ["Need clearer explanation"],
            "sentiment": sentiment,
            "safety": safety,
            "severity_label": row["severity_label"],
            "intent": row["intent"],
            "expected": expected,
        }
        lora_pipeline.append_feedback(feedback_row)
        added += 1
    return added


def train_once(label: str, epochs: int = 2, max_samples: int = 1000) -> dict:
    run_id = f"{label}_{uuid.uuid4().hex[:10]}"
    return lora_pipeline.train_now(run_id=run_id, epochs=epochs, max_samples=max_samples)


def main() -> None:
    data = ROOT / "data"
    reports: list[dict] = []
    batches = ["batch1", "batch2", "batch3"]

    for i, b in enumerate(batches, start=1):
        train_path = data / f"{b}_train.json"
        test_path = data / f"{b}_test.json"
        if not train_path.exists() or not test_path.exists():
            raise SystemExit(f"missing dataset files for {b}: {train_path} / {test_path}")

        added = append_batch_train_rows(train_path)
        train_result = train_once(label=b, epochs=2 if i < 3 else 3, max_samples=1000)
        eval_report = eval_dataset(test_path)
        item = {
            "batch": b,
            "train_rows_added": added,
            "train_result": train_result,
            "test_eval": eval_report,
        }
        reports.append(item)
        print(
            json.dumps(
                {
                    "batch": b,
                    "added": added,
                    "exact_match_accuracy": eval_report.get("exact_match_accuracy"),
                    "decision_acc": eval_report.get("field_accuracy", {}).get("decision"),
                    "safety_status_acc": eval_report.get("field_accuracy", {}).get("safety_status"),
                },
                indent=2,
            ),
            flush=True,
        )

    out = data / "three_batch_training_report.json"
    out.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(json.dumps({"done": True, "report_path": str(out)}, indent=2))


if __name__ == "__main__":
    main()
