#!/usr/bin/env python3
"""Google Colab worker for remote training jobs.

Usage in Colab:

1) Upload or clone this repo.
2) Set env vars in a Colab cell:
   %env BACKEND_URL=http://<your-public-backend-url>
   %env COLAB_SHARED_TOKEN=<same token as backend COLAB_SHARED_TOKEN>
3) Run:
   !python scripts/colab_remote_worker.py
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parent.parent
BACKEND = os.getenv("BACKEND_URL", "").rstrip("/")
TOKEN = os.getenv("COLAB_SHARED_TOKEN", "")
WORKER_ID = os.getenv("COLAB_WORKER_ID", "colab-gpu-worker")


def _post(path: str, payload: dict):
    r = requests.post(f"{BACKEND}{path}", json=payload, timeout=60)
    r.raise_for_status()
    return r.json()


def _claim_next():
    return _post(
        "/training/remote/claim-next",
        {"token": TOKEN, "worker_id": WORKER_ID},
    )


def _progress(job_id: str, phase: str, message: str, percent: int):
    _post(
        f"/training/remote/jobs/{job_id}/progress",
        {
            "token": TOKEN,
            "phase": phase,
            "message": message,
            "percent": percent,
        },
    )


def _complete(job_id: str, result: dict):
    _post(
        f"/training/remote/jobs/{job_id}/complete",
        {"token": TOKEN, "result": result},
    )


def _fail(job_id: str, error: str):
    _post(
        f"/training/remote/jobs/{job_id}/fail",
        {"token": TOKEN, "error": error},
    )


def _run_job(job: dict) -> dict:
    job_id = job["job_id"]
    spec = job.get("spec") or {}
    runner = spec.get("runner_script") or "scripts/train_batch2_batch3_progress.py"
    cmd = ["python3", runner]
    t0 = time.time()
    _progress(job_id, "running", f"Launching {runner}", 10)
    proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    elapsed = round(time.time() - t0, 2)

    report_path = ROOT / (spec.get("report_path") or "data/batch2_batch3_training_report.json")
    report = None
    if report_path.exists():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            report = None

    result = {
        "elapsed_seconds": elapsed,
        "returncode": proc.returncode,
        "stdout_tail": (proc.stdout or "")[-6000:],
        "stderr_tail": (proc.stderr or "")[-6000:],
        "report_path": str(report_path),
        "report": report,
    }
    if proc.returncode != 0:
        raise RuntimeError(f"runner failed rc={proc.returncode}")
    return result


def main():
    if not BACKEND:
        raise SystemExit("BACKEND_URL is not set")
    if not TOKEN:
        raise SystemExit("COLAB_SHARED_TOKEN is not set")

    print(f"[colab-worker] backend={BACKEND} worker_id={WORKER_ID}", flush=True)
    while True:
        try:
            claim = _claim_next()
            if not claim.get("claimed"):
                print("[colab-worker] no queued jobs; sleeping 20s", flush=True)
                time.sleep(20)
                continue

            job = claim["job"]
            job_id = job["job_id"]
            print(f"[colab-worker] claimed job {job_id}", flush=True)
            _progress(job_id, "running", "Training started on Colab GPU", 20)
            result = _run_job(job)
            _progress(job_id, "uploading", "Uploading final result to backend", 95)
            _complete(job_id, result)
            print(f"[colab-worker] completed job {job_id}", flush=True)
        except KeyboardInterrupt:
            print("\n[colab-worker] stopped by user", flush=True)
            break
        except Exception as exc:
            print(f"[colab-worker] error: {exc}", flush=True)
            # If we have an active claimed job, try to mark it failed.
            try:
                if "job_id" in locals():
                    _fail(job_id, str(exc))
            except Exception:
                pass
            time.sleep(10)


if __name__ == "__main__":
    main()
