from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent.parent
REMOTE_JOBS_PATH = ROOT / "results" / "remote_train_jobs.json"
_LOCK = threading.Lock()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_jobs() -> list[dict[str, Any]]:
    if not REMOTE_JOBS_PATH.exists():
        return []
    try:
        data = json.loads(REMOTE_JOBS_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _write_jobs(rows: list[dict[str, Any]]) -> None:
    REMOTE_JOBS_PATH.parent.mkdir(parents=True, exist_ok=True)
    REMOTE_JOBS_PATH.write_text(json.dumps(rows[-500:], indent=2), encoding="utf-8")


def _mask_token(token: str) -> str:
    if not token:
        return ""
    if len(token) < 8:
        return "***"
    return f"{token[:3]}***{token[-2:]}"


def verify_shared_token(token: str | None) -> bool:
    expected = os.getenv("COLAB_SHARED_TOKEN", "").strip()
    if not expected:
        # fail-safe: no token configured means remote endpoints are disabled
        return False
    return (token or "").strip() == expected


def create_remote_job(
    *,
    requested_by: str = "frontend",
    batches: list[str] | None = None,
    epochs_batch2: int = 2,
    epochs_batch3: int = 3,
) -> dict[str, Any]:
    batches = batches or ["batch2", "batch3"]
    job = {
        "job_id": f"colab_{uuid.uuid4().hex[:10]}",
        "provider": "google_colab",
        "status": "queued",
        "created_at": _utc_now_iso(),
        "claimed_at": None,
        "started_at": None,
        "ended_at": None,
        "last_heartbeat_at": None,
        "requested_by": requested_by,
        "spec": {
            "batches": batches,
            "epochs_batch2": int(epochs_batch2),
            "epochs_batch3": int(epochs_batch3),
            "runner_script": "scripts/train_batch2_batch3_progress.py",
            "report_path": "data/batch2_batch3_training_report.json",
        },
        "progress": {
            "phase": "queued",
            "message": "Waiting for Colab worker to claim this job",
            "percent": 0,
        },
        "result": None,
        "error": None,
    }
    with _LOCK:
        rows = _read_jobs()
        rows.append(job)
        _write_jobs(rows)
    return job


def list_jobs(limit: int = 30) -> list[dict[str, Any]]:
    rows = _read_jobs()
    return list(reversed(rows))[: max(1, int(limit))]


def get_job(job_id: str) -> dict[str, Any] | None:
    rows = _read_jobs()
    for row in rows:
        if row.get("job_id") == job_id:
            return row
    return None


def claim_next_job(worker_id: str) -> dict[str, Any] | None:
    with _LOCK:
        rows = _read_jobs()
        claimed = None
        now = _utc_now_iso()
        for row in rows:
            if row.get("status") == "queued":
                row["status"] = "claimed"
                row["claimed_at"] = now
                row["started_at"] = now
                row["last_heartbeat_at"] = now
                row["worker_id"] = worker_id
                row["progress"] = {
                    "phase": "claimed",
                    "message": f"Claimed by worker {worker_id}",
                    "percent": 3,
                }
                claimed = row
                break
        if claimed is not None:
            _write_jobs(rows)
        return claimed


def update_progress(job_id: str, *, phase: str, message: str, percent: int | None = None) -> dict[str, Any] | None:
    with _LOCK:
        rows = _read_jobs()
        hit = None
        for row in rows:
            if row.get("job_id") != job_id:
                continue
            row["last_heartbeat_at"] = _utc_now_iso()
            row.setdefault("progress", {})
            row["progress"]["phase"] = phase
            row["progress"]["message"] = message
            if percent is not None:
                row["progress"]["percent"] = max(0, min(100, int(percent)))
            if row.get("status") in ("queued", "claimed"):
                row["status"] = "running"
            hit = row
            break
        if hit is not None:
            _write_jobs(rows)
        return hit


def complete_job(job_id: str, result: dict[str, Any]) -> dict[str, Any] | None:
    with _LOCK:
        rows = _read_jobs()
        hit = None
        for row in rows:
            if row.get("job_id") != job_id:
                continue
            row["status"] = "completed"
            row["ended_at"] = _utc_now_iso()
            row["last_heartbeat_at"] = row["ended_at"]
            row["result"] = result
            row["error"] = None
            row["progress"] = {
                "phase": "completed",
                "message": "Remote training completed successfully",
                "percent": 100,
            }
            hit = row
            break
        if hit is not None:
            _write_jobs(rows)
        return hit


def fail_job(job_id: str, error: str) -> dict[str, Any] | None:
    with _LOCK:
        rows = _read_jobs()
        hit = None
        for row in rows:
            if row.get("job_id") != job_id:
                continue
            row["status"] = "failed"
            row["ended_at"] = _utc_now_iso()
            row["last_heartbeat_at"] = row["ended_at"]
            row["error"] = str(error)[:1000]
            row["progress"] = {
                "phase": "failed",
                "message": str(error)[:200],
                "percent": row.get("progress", {}).get("percent", 0),
            }
            hit = row
            break
        if hit is not None:
            _write_jobs(rows)
        return hit


def diagnostics() -> dict[str, Any]:
    token = os.getenv("COLAB_SHARED_TOKEN", "").strip()
    return {
        "token_configured": bool(token),
        "token_hint": _mask_token(token),
        "jobs_path": str(REMOTE_JOBS_PATH),
    }
