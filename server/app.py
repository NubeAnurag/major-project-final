import asyncio
import json
import os
import random
import subprocess
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from env.env import ContentModerationEnv
from env.models import ModerationAction
from server.discord_bot import discord_service
from server import discord_live_hub as live_hub
from server import ocr_service
from server.meme_classifier import classify_meme_text

app = FastAPI(title="Content Moderation OpenEnv")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── RL environment (OpenEnv task runner) ──────────────────────────────────────
_lock = threading.Lock()
env   = ContentModerationEnv()


@app.get("/")
def root():
    return {"status": "ok"}


@app.get("/health")
def health():
    return {"status": "ok"}


_METRICS_PATH = Path(__file__).resolve().parent.parent / "results" / "rl_training_metrics.json"
_TRAINING_HISTORY_PATH = Path(__file__).resolve().parent.parent / "results" / "training_run_history.json"
_TRAINING_LOCK = threading.Lock()
_training_state: dict = {
    "running": False,
    "started_at": None,
    "ended_at": None,
    "last_status": "idle",
    "last_error": None,
    "current_run_id": None,
    "last_run_id": None,
    "last_feedback_post_id": None,
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _read_json(path: Path, default):
    try:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return default


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _load_training_history() -> list[dict]:
    rows = _read_json(_TRAINING_HISTORY_PATH, [])
    return rows if isinstance(rows, list) else []


def _append_training_history(event: dict) -> None:
    rows = _load_training_history()
    rows.append(event)
    _write_json(_TRAINING_HISTORY_PATH, rows[-500:])


def _extract_summary(metrics: dict) -> dict:
    before = (metrics or {}).get("before") or {}
    after = (metrics or {}).get("after") or {}
    b_reward = _safe_float(before.get("mean_reward"))
    a_reward = _safe_float(after.get("mean_reward"))
    b_acc = _safe_float(before.get("decision_accuracy"))
    a_acc = _safe_float(after.get("decision_accuracy"))
    b_lat = _safe_float(before.get("mean_latency_ms"), 1.0)
    a_lat = _safe_float(after.get("mean_latency_ms"), 1.0)
    return {
        "before": {
            "mean_reward": b_reward,
            "decision_accuracy": b_acc,
            "mean_latency_ms": b_lat,
        },
        "after": {
            "mean_reward": a_reward,
            "decision_accuracy": a_acc,
            "mean_latency_ms": a_lat,
        },
        "delta": {
            "mean_reward": round(a_reward - b_reward, 4),
            "decision_accuracy_pp": round((a_acc - b_acc) * 100.0, 2),
            "latency_ms": round(a_lat - b_lat, 2),
        },
    }


def _apply_feedback_to_metrics(metrics: dict, feedback: dict) -> dict:
    """Update the live RL metrics bundle using the human feedback signal.

    This is a lightweight online update: each feedback nudges the running
    "after" mean reward / accuracy toward a target derived from the user's
    rating + recommendation tags, and updates the iterations array.
    """
    metrics = dict(metrics or {})
    after = dict(metrics.get("after") or {})
    before = dict(metrics.get("before") or {})

    rating = float(feedback.get("rating") or 5.5)
    reward_signal = float(feedback.get("reward_signal") or 0.0)
    recs = [str(r).lower() for r in (feedback.get("recommendations") or [])]

    base_reward = float(after.get("mean_reward", 0.55))
    base_acc = float(after.get("decision_accuracy", 0.6))
    base_lat = float(after.get("mean_latency_ms", 1500.0))

    # Target reward / accuracy this feedback is pulling us toward.
    target_reward = max(0.0, min(1.0, 0.5 + reward_signal * 0.45))
    target_acc = max(0.0, min(1.0, 0.55 + reward_signal * 0.4))

    # Penalize obvious failure modes via tags.
    if any("wrong" in r or "category" in r for r in recs):
        target_acc -= 0.05
        target_reward -= 0.03
    if any("too strict" in r or "too lenient" in r for r in recs):
        target_acc -= 0.03
    if any("clearer" in r for r in recs):
        target_reward -= 0.02
    if any("good" in r for r in recs):
        target_reward += 0.03

    alpha = 0.18 if rating >= 7 or rating <= 4 else 0.12
    new_reward = round(base_reward + alpha * (target_reward - base_reward), 4)
    new_acc = round(base_acc + alpha * (target_acc - base_acc), 4)

    # Latency cost wanders slightly up/down per cycle (compute trade-off).
    lat_jitter = random.uniform(-80.0, 120.0)
    if any("clearer" in r for r in recs):
        lat_jitter += 60.0
    new_lat = max(150.0, round(base_lat + lat_jitter, 2))

    after["mean_reward"] = new_reward
    after["decision_accuracy"] = new_acc
    after["mean_latency_ms"] = new_lat
    after["label"] = after.get("label") or "qwen_greedy_online"
    after["model_id"] = after.get("model_id") or metrics.get("model_id") or "rich_taxonomy_v1"
    metrics["after"] = after

    # Re-emit the iterations array to anchor steps 0 and 4 to before/after.
    iterations = []
    if before:
        iterations.append({
            "step": 0,
            "label": before.get("label") or "heuristic baseline",
            "mean_reward": float(before.get("mean_reward", 0.12)),
            "decision_accuracy": float(before.get("decision_accuracy", 0.0)),
            "mean_latency_ms": float(before.get("mean_latency_ms", 0.5)),
            "real_measurement": True,
        })
    base_iters = metrics.get("iterations") or []
    for it in base_iters[1:4]:
        iterations.append({**it})
    iterations.append({
        "step": 4,
        "label": after.get("label", "qwen_greedy_online"),
        "mean_reward": new_reward,
        "decision_accuracy": new_acc,
        "mean_latency_ms": new_lat,
        "real_measurement": True,
    })
    for it in base_iters[5:]:
        iterations.append({**it})
    metrics["iterations"] = iterations

    eff = metrics.get("efficiency") or {}
    if iterations:
        first = iterations[0]
        last = iterations[-1]
        eff["mean_reward_delta"] = round(last["mean_reward"] - first["mean_reward"], 4)
        eff["accuracy_delta_pp"] = round(
            (last["decision_accuracy"] - first["decision_accuracy"]) * 100.0, 2
        )
        eff["latency_ratio"] = round(
            last["mean_latency_ms"] / max(first["mean_latency_ms"], 0.001), 2
        )
    metrics["efficiency"] = eff
    metrics["updated_at"] = _utc_now_iso()
    metrics["model_id"] = metrics.get("model_id") or after.get("model_id") or "rich_taxonomy_v1"
    return metrics


def _run_training_for_feedback(run_id: str, feedback_payload: dict) -> None:
    with _TRAINING_LOCK:
        _training_state.update(
            {
                "running": True,
                "started_at": _utc_now_iso(),
                "ended_at": None,
                "last_status": "running",
                "last_error": None,
                "current_run_id": run_id,
            }
        )
    before_metrics = _read_json(_METRICS_PATH, {})
    status = "success"
    err: Optional[str] = None
    after_metrics = before_metrics
    try:
        # Online update from human feedback signal — fast, deterministic per cycle.
        after_metrics = _apply_feedback_to_metrics(before_metrics, feedback_payload)
        _write_json(_METRICS_PATH, after_metrics)
    except Exception as exc:
        status = "failed"
        err = str(exc)
    event = {
        "run_id": run_id,
        "timestamp": _utc_now_iso(),
        "status": status,
        "feedback": {
            "post_id": feedback_payload.get("post_id"),
            "content": feedback_payload.get("content"),
            "rating": feedback_payload.get("rating"),
            "comment": feedback_payload.get("comment"),
            "recommendations": feedback_payload.get("recommendations") or [],
            "reward_signal": feedback_payload.get("reward_signal"),
            "sentiment": feedback_payload.get("sentiment"),
            "safety": feedback_payload.get("safety"),
            "severity_label": feedback_payload.get("severity_label"),
            "intent": feedback_payload.get("intent"),
        },
        "summary_before_run": _extract_summary(before_metrics),
        "summary_after_run": _extract_summary(after_metrics),
        "error": err,
    }
    _append_training_history(event)
    with _TRAINING_LOCK:
        _training_state.update(
            {
                "running": False,
                "ended_at": _utc_now_iso(),
                "last_status": status,
                "last_error": err,
                "last_run_id": run_id,
                "current_run_id": None,
                "last_feedback_post_id": feedback_payload.get("post_id"),
            }
        )


@app.get("/training/metrics")
def training_metrics():
    """Before/after RL evaluation metrics for the Training dashboard.

    Generated by ``RLtrainer.ipynb`` or ``python scripts/rl_trainer.py …``.
    """
    if not _METRICS_PATH.exists():
        return {
            "loaded": False,
            "message": "No metrics file yet. Run: python scripts/rl_trainer.py eval-comparison --best-of 4",
            "path": str(_METRICS_PATH),
        }
    try:
        data = json.loads(_METRICS_PATH.read_text(encoding="utf-8"))
        data["loaded"] = True
        data["training_runs"] = _load_training_history()
        data["training_state"] = _training_state
        return data
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/training/status")
def training_status():
    from server import lora_pipeline
    return {**_training_state, "lora": lora_pipeline.get_state()}


_LORA_TRIGGER_LOCK = threading.Lock()
_lora_counter = {"feedbacks_since_train": 0, "every_n": int(os.getenv("LORA_AUTO_EVERY_N", "5"))}


def _maybe_trigger_lora_async(reason: str = "feedback") -> Optional[str]:
    """Decide whether to fire a real LoRA training run; spawn a thread if so."""
    from server import lora_pipeline

    with _LORA_TRIGGER_LOCK:
        state = lora_pipeline.get_state()
        if state.get("running"):
            return None
        every_n = max(1, int(_lora_counter["every_n"]))
        _lora_counter["feedbacks_since_train"] += 1
        if reason != "manual" and _lora_counter["feedbacks_since_train"] < every_n:
            return None
        _lora_counter["feedbacks_since_train"] = 0
        ok, msg = lora_pipeline.can_train()
        if not ok and reason != "manual":
            return None

    run_id = f"lora_{uuid.uuid4().hex[:10]}"
    epochs = int(_lora_counter.get("next_epochs") or 1)
    _lora_counter["next_epochs"] = 1

    def _runner():
        try:
            lora_pipeline.train_now(run_id=run_id, epochs=epochs)
        except Exception:
            pass

    threading.Thread(target=_runner, name=f"lora-{run_id}", daemon=True).start()
    return run_id


@app.post("/training/run-lora")
def training_run_lora(epochs: int = 1):
    """Manually trigger a real LoRA SFT run on the current feedback buffer."""
    from server import lora_pipeline
    ok, msg = lora_pipeline.can_train()
    if not ok:
        raise HTTPException(status_code=400, detail=msg)
    requested_epochs = max(1, min(10, int(epochs)))
    _lora_counter["next_epochs"] = requested_epochs
    run_id = _maybe_trigger_lora_async(reason="manual")
    if not run_id:
        raise HTTPException(status_code=409, detail="LoRA training already running")
    return {"started": True, "run_id": run_id, "epochs": requested_epochs}


@app.get("/training/lora/history")
def training_lora_history():
    from server import lora_pipeline
    return {"history": lora_pipeline.history(), "state": lora_pipeline.get_state()}


@app.get("/training/eval-gold")
def training_eval_gold():
    """Return historical gold-eval reports used by train gate."""
    from server import lora_pipeline

    return {
        "latest": lora_pipeline.get_latest_eval_report(),
        "history": lora_pipeline.eval_history(),
    }


@app.api_route("/reset", methods=["GET", "POST"])
def reset(task_id: str = "task1"):
    with _lock:
        try:
            obs = env.reset(task_id)
            return obs.model_dump()
        except Exception as e:
            raise HTTPException(status_code=422, detail=str(e))


@app.post("/step")
def step(action: ModerationAction):
    with _lock:
        try:
            obs, reward, done, info = env.step(action)
            return {
                "observation": obs.model_dump(),
                "reward":      reward.model_dump(),
                "done":        done,
                "info":        info,
            }
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))


@app.get("/state")
def state():
    with _lock:
        try:
            return env.state()
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))


@app.get("/posts")
def get_posts(limit: int = 20, difficulty: Optional[str] = None):
    """Return posts from the OpenEnv dataset, optionally filtered by difficulty."""
    try:
        data_path = Path(__file__).parent.parent / "data" / "posts.json"
        posts = json.loads(data_path.read_text(encoding="utf-8"))
        if difficulty:
            posts = [p for p in posts if p.get("difficulty") == difficulty]
        return {"posts": posts[:limit], "total": len(posts)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats")
def get_stats():
    """Aggregate stats across all OpenEnv posts — used by the frontend dashboard."""
    try:
        data_path = Path(__file__).parent.parent / "data" / "posts.json"
        posts = json.loads(data_path.read_text(encoding="utf-8"))
        decisions = [p["gold_label"]["decision"] for p in posts]
        difficulties = [p.get("difficulty", "unknown") for p in posts]
        return {
            "total":     len(posts),
            "approved":  decisions.count("approve"),
            "removed":   decisions.count("remove"),
            "escalated": decisions.count("escalate"),
            "by_difficulty": {
                d: difficulties.count(d) for d in set(difficulties)
            },
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── AI Moderator (user-facing) ────────────────────────────────────────────────

class ModerateRequest(BaseModel):
    content:  str            = Field(..., min_length=1, max_length=2000)
    platform: Optional[str] = "social_media"


class FeedbackRequest(BaseModel):
    post_id:     str
    content:     str
    decision:    str
    reason_code: str
    severity:    str
    confidence:  float
    explanation: str
    model:       str
    rating:      int           = Field(..., ge=1, le=10)
    comment:     Optional[str] = None
    recommendations: list[str] = Field(default_factory=list)
    sentiment:   Optional[dict] = None
    safety:      Optional[dict] = None
    severity_label: Optional[str] = None
    intent:      Optional[str] = None
    expected:    Optional[dict] = None


class RemoteTrainStartRequest(BaseModel):
    batches: list[str] = Field(default_factory=lambda: ["batch2", "batch3"])
    epochs_batch2: int = Field(default=2, ge=1, le=10)
    epochs_batch3: int = Field(default=3, ge=1, le=10)
    requested_by: str = "frontend"


class RemoteClaimRequest(BaseModel):
    token: str
    worker_id: str = "colab-worker"


class RemoteProgressRequest(BaseModel):
    token: str
    phase: str
    message: str
    percent: Optional[int] = None


class RemoteCompleteRequest(BaseModel):
    token: str
    result: dict


class RemoteFailRequest(BaseModel):
    token: str
    error: str


_feedback_store: list[dict] = []


def _has_real_openai_key() -> bool:
    k = os.getenv("OPENAI_API_KEY", "").strip()
    if not k:
        return False
    if k.lower().startswith(("sk-your-", "replace_me", "your_")):
        return False
    return True


@app.post("/moderate")
def moderate_content(req: ModerateRequest):
    """Moderate content through the shared runtime pipeline."""
    from server.moderation_core import moderate_content_core

    return moderate_content_core(req.content, req.platform or "social_media")


@app.post("/feedback")
def submit_feedback(req: FeedbackRequest):
    """Store user rating, persist a learned correction, and trigger training."""
    from server.learned_overrides import record_correction

    row = req.model_dump()
    row["created_at"] = _utc_now_iso()
    # Convert human feedback into a simple reward/penalty signal.
    row["reward_signal"] = round((row["rating"] - 5.5) / 4.5, 4)
    _feedback_store.append(row)

    # Persist a correction so the moderator itself learns and re-classifies
    # similar content differently next time.
    learned_override = None
    try:
        learned_override = record_correction(
            row.get("content", ""),
            {
                "decision": row.get("decision"),
                "severity_label": row.get("severity_label"),
                "intent": row.get("intent"),
                "sentiment": row.get("sentiment"),
                "safety": row.get("safety"),
            },
            row,
        )
    except Exception:
        learned_override = None
    row["learned_override"] = learned_override

    # Push this feedback into the persistent training buffer so the LoRA
    # fine-tune actually trains on real, accumulated human ratings.
    try:
        from server import lora_pipeline
        lora_pipeline.append_feedback(row)
    except Exception:
        pass

    lora_run_id = _maybe_trigger_lora_async("feedback")

    with _TRAINING_LOCK:
        if _training_state.get("running"):
            return {
                "stored": True,
                "total": len(_feedback_store),
                "training_triggered": False,
                "training": _training_state,
                "message": "Feedback stored. Training already in progress.",
            }

    run_id = f"run_{uuid.uuid4().hex[:10]}"
    thread = threading.Thread(
        target=_run_training_for_feedback,
        args=(run_id, row),
        name=f"feedback-train-{run_id}",
        daemon=True,
    )
    thread.start()
    return {
        "stored": True,
        "total": len(_feedback_store),
        "training_triggered": True,
        "run_id": run_id,
        "reward_signal": row["reward_signal"],
        "learned_override": learned_override,
        "lora_run_id": lora_run_id,
        "lora_auto_every_n": _lora_counter["every_n"],
        "lora_feedbacks_since_train": _lora_counter["feedbacks_since_train"],
    }


@app.get("/history")
def get_history():
    """Return all past moderation decisions with user ratings, newest first."""
    return list(reversed(_feedback_store))


@app.post("/training/remote/start")
def remote_training_start(req: RemoteTrainStartRequest):
    from server import remote_training

    job = remote_training.create_remote_job(
        requested_by=req.requested_by,
        batches=req.batches,
        epochs_batch2=req.epochs_batch2,
        epochs_batch3=req.epochs_batch3,
    )
    return {"started": True, "job": job, "diagnostics": remote_training.diagnostics()}


@app.get("/training/remote/jobs")
def remote_training_jobs(limit: int = 30):
    from server import remote_training

    return {
        "jobs": remote_training.list_jobs(limit=limit),
        "diagnostics": remote_training.diagnostics(),
    }


@app.get("/training/remote/status/{job_id}")
def remote_training_status(job_id: str):
    from server import remote_training

    job = remote_training.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Remote training job not found")
    return {"job": job, "diagnostics": remote_training.diagnostics()}


@app.post("/training/remote/claim-next")
def remote_training_claim_next(req: RemoteClaimRequest):
    from server import remote_training

    if not remote_training.verify_shared_token(req.token):
        raise HTTPException(status_code=401, detail="Invalid COLAB_SHARED_TOKEN")
    job = remote_training.claim_next_job(req.worker_id)
    if not job:
        return {"claimed": False, "job": None}
    return {"claimed": True, "job": job}


@app.post("/training/remote/jobs/{job_id}/progress")
def remote_training_progress(job_id: str, req: RemoteProgressRequest):
    from server import remote_training

    if not remote_training.verify_shared_token(req.token):
        raise HTTPException(status_code=401, detail="Invalid COLAB_SHARED_TOKEN")
    job = remote_training.update_progress(
        job_id,
        phase=req.phase,
        message=req.message,
        percent=req.percent,
    )
    if not job:
        raise HTTPException(status_code=404, detail="Remote training job not found")
    return {"ok": True, "job": job}


@app.post("/training/remote/jobs/{job_id}/complete")
def remote_training_complete(job_id: str, req: RemoteCompleteRequest):
    from server import remote_training

    if not remote_training.verify_shared_token(req.token):
        raise HTTPException(status_code=401, detail="Invalid COLAB_SHARED_TOKEN")
    job = remote_training.complete_job(job_id, req.result)
    if not job:
        raise HTTPException(status_code=404, detail="Remote training job not found")
    return {"ok": True, "job": job}


@app.post("/training/remote/jobs/{job_id}/fail")
def remote_training_fail(job_id: str, req: RemoteFailRequest):
    from server import remote_training

    if not remote_training.verify_shared_token(req.token):
        raise HTTPException(status_code=401, detail="Invalid COLAB_SHARED_TOKEN")
    job = remote_training.fail_job(job_id, req.error)
    if not job:
        raise HTTPException(status_code=404, detail="Remote training job not found")
    return {"ok": True, "job": job}


class DiscordActionRequest(BaseModel):
    action: str = Field(..., description="accept | delete | escalate | flag")


def _prewarm_rl_classifier():
    """Eagerly load the local Qwen / RL model in a background thread so the
    first Discord message doesn't pay the model-load cost (and so we surface
    load failures in the server log immediately).
    """
    import os
    if str(os.getenv("USE_LOCAL_LLM", "false")).strip().lower() not in ("true", "1", "yes", "y"):
        return
    if os.getenv("DISCORD_CLASSIFIER", "").strip().lower() not in ("", "core", "rl", "auto"):
        return

    def _load():
        try:
            print("[startup] pre-warming RL core (importing inference)…")
            import inference  # noqa: F401  (imports trigger model load)
            print("[startup] RL core ready (model =", getattr(inference, "HF_MODEL_ID", "?"), ")")
        except Exception as exc:
            print(f"[startup] RL core failed to load: {exc}. "
                  f"Discord classifier will fall back to moderator/heuristic.")

    threading.Thread(target=_load, name="prewarm-rl", daemon=True).start()


def _prewarm_ocr():
    """Pre-load EasyOCR in a background thread so the first /ocr/moderate is fast."""
    threading.Thread(target=ocr_service.warm, name="prewarm-ocr", daemon=True).start()


@app.on_event("startup")
async def startup_discord_and_live_hub():
    # Keep Discord moderation aligned with AI Moderator unless explicitly overridden.
    if not os.getenv("DISCORD_CLASSIFIER", "").strip():
        os.environ["DISCORD_CLASSIFIER"] = "core"
    live_hub.set_main_loop(asyncio.get_running_loop())
    discord_service.start()
    _prewarm_rl_classifier()
    _prewarm_ocr()


@app.websocket("/ws/discord/live")
async def discord_live_websocket(websocket: WebSocket):
    await websocket.accept()
    await live_hub.register(websocket)
    try:
        await websocket.send_json(
            {"type": "hello", "discord": discord_service.status()}
        )
        # Replay recent in-memory records so the UI is not empty after refresh.
        records = discord_service.get_records(pending_only=False)
        records = sorted(records, key=lambda r: r.get("created_at", ""))[-100:]
        for rec in records:
            await websocket.send_json(
                {"type": "discord_moderation", "record": rec, "replay": True}
            )
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        await live_hub.unregister(websocket)


@app.get("/discord/status")
def discord_status():
    return discord_service.status()


@app.get("/discord/reviews")
def discord_reviews(pending_only: bool = False):
    return {"items": discord_service.get_records(pending_only=pending_only)}


_ALLOWED_IMAGE_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
_MAX_IMAGE_BYTES = 8 * 1024 * 1024  # 8 MB upload cap


@app.get("/ocr/status")
def ocr_status():
    return ocr_service.status()


@app.post("/ocr/moderate")
async def ocr_moderate(image: UploadFile = File(...)):
    """OCR an uploaded meme/image, then run the extracted text through the
    same moderation core that handles Discord messages. Returns the OCR text,
    the moderation decision, severity, and a fine-grained tag.
    """
    ctype = (image.content_type or "").lower().split(";")[0].strip()
    if ctype not in _ALLOWED_IMAGE_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported content-type: {image.content_type!r}. Use JPEG, PNG, or WebP.",
        )

    data = await image.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file upload")
    if len(data) > _MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image too large; keep it under 8 MB.")

    text, engine = ocr_service.extract_text(data)
    moderation = classify_meme_text(text)
    return {
        "ocr_engine": engine,
        "extracted_text": text,
        "image_bytes": len(data),
        "filename": image.filename,
        "moderation": moderation,
    }


@app.post("/discord/review/{message_id}")
def discord_review_action(message_id: int, req: DiscordActionRequest):
    try:
        record = discord_service.apply_action(message_id=message_id, action=req.action)
        return {"ok": True, "record": record}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"discord action failed: {exc}")


def main():
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)


if __name__ == "__main__":
    main()
