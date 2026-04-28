#!/usr/bin/env python3
from __future__ import annotations

import json
import sys
import time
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
            "explanation": "batch-supervised training row",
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


def run_batch(batch: str, epochs: int, max_samples: int = 1200) -> dict:
    data = ROOT / "data"
    train_path = data / f"{batch}_train.json"
    test_path = data / f"{batch}_test.json"
    if not train_path.exists() or not test_path.exists():
        raise RuntimeError(f"missing dataset files for {batch}")

    t0 = time.time()
    print(f"\n=== {batch.upper()} START ===", flush=True)
    print(f"[{batch}] appending supervised rows from {train_path.name}", flush=True)
    added = append_batch_train_rows(train_path)
    print(f"[{batch}] appended rows: {added}", flush=True)

    run_id = f"{batch}_{uuid.uuid4().hex[:10]}"
    print(f"[{batch}] LoRA training start run_id={run_id} epochs={epochs} max_samples={max_samples}", flush=True)
    train_t0 = time.time()
    train_result = lora_pipeline.train_now(
        run_id=run_id,
        epochs=epochs,
        max_samples=max_samples,
    )
    train_elapsed = round(time.time() - train_t0, 2)
    print(f"[{batch}] LoRA training done in {train_elapsed}s", flush=True)

    eval_t0 = time.time()
    print(f"[{batch}] evaluating on {test_path.name}", flush=True)
    eval_report = eval_dataset(test_path)
    eval_elapsed = round(time.time() - eval_t0, 2)
    total_elapsed = round(time.time() - t0, 2)
    print(
        f"[{batch}] eval done in {eval_elapsed}s | "
        f"exact={eval_report.get('exact_match_accuracy')} | "
        f"decision={eval_report.get('field_accuracy', {}).get('decision')} | "
        f"safety_status={eval_report.get('field_accuracy', {}).get('safety_status')}",
        flush=True,
    )
    print(f"=== {batch.upper()} END total={total_elapsed}s ===\n", flush=True)

    return {
        "batch": batch,
        "rows_added": added,
        "timing_seconds": {
            "train": train_elapsed,
            "eval": eval_elapsed,
            "total": total_elapsed,
        },
        "train_result": train_result,
        "eval": eval_report,
    }


def main() -> None:
    overall_t0 = time.time()
    report = []
    report.append(run_batch("batch2", epochs=2, max_samples=1200))
    report.append(run_batch("batch3", epochs=3, max_samples=1200))
    overall = round(time.time() - overall_t0, 2)

    out = ROOT / "data" / "batch2_batch3_training_report.json"
    out.write_text(json.dumps({"overall_time_seconds": overall, "batches": report}, indent=2), encoding="utf-8")
    print(json.dumps({"done": True, "overall_time_seconds": overall, "report_path": str(out)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
