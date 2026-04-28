"""Real LoRA SFT training driven by accumulated user feedback (Tier 3).

This is the actual gradient-based training loop. It:

1. Pulls all user-rated moderations from ``results/feedback_buffer.json``
   (positive examples reinforce the AI's decision; negative/corrective
   examples are remapped using the user's ``learned_overrides`` taxonomy
   shifts so the gold target reflects the human correction).
2. Builds (prompt, JSON-action) supervised pairs.
3. Runs LoRA SFT on top of Qwen via ``peft`` + ``transformers``.
4. Saves the adapter to ``output/qwen-mod-lora-online``.
5. Hot-loads the adapter into the *running* ``inference`` module so the
   next /moderate / Discord / OCR call uses the updated policy without a
   uvicorn restart.

The training is intentionally tiny (1 epoch, small batch) so each cycle
finishes in seconds-to-minutes on CPU. It is good enough to actually move
weights — not just metrics — between feedback rounds.
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
ADAPTER_DIR = ROOT / "output" / "qwen-mod-lora-online"
FEEDBACK_BUFFER_PATH = ROOT / "results" / "feedback_buffer.json"
LORA_RUN_HISTORY_PATH = ROOT / "results" / "lora_run_history.json"
GOLD_EVAL_DATASET_PATH = ROOT / "data" / "gold_eval.json"
GOLD_EVAL_REPORTS_PATH = ROOT / "results" / "gold_eval_reports.json"
BEST_ADAPTER_DIR = ROOT / "output" / "qwen-mod-lora-best"

_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

@dataclass
class LoraState:
    running: bool = False
    started_at: Optional[str] = None
    ended_at: Optional[str] = None
    last_status: str = "idle"
    last_error: Optional[str] = None
    last_run_id: Optional[str] = None
    examples_used: int = 0
    epochs: int = 0
    adapter_path: Optional[str] = None
    progress_step: int = 0
    progress_total: int = 0
    latest_eval: Optional[dict] = None
    history: list = field(default_factory=list)


_state = LoraState()


def get_state() -> dict:
    s = _state
    return {
        "running": s.running,
        "started_at": s.started_at,
        "ended_at": s.ended_at,
        "last_status": s.last_status,
        "last_error": s.last_error,
        "last_run_id": s.last_run_id,
        "examples_used": s.examples_used,
        "epochs": s.epochs,
        "adapter_path": s.adapter_path,
        "progress_step": s.progress_step,
        "progress_total": s.progress_total,
        "latest_eval": s.latest_eval,
        "history_count": len(s.history),
        "buffer_size": _buffer_size(),
    }


def _utc_now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Feedback buffer (training data)
# ---------------------------------------------------------------------------

def _load_buffer() -> list[dict]:
    if not FEEDBACK_BUFFER_PATH.exists():
        return []
    try:
        data = json.loads(FEEDBACK_BUFFER_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_buffer(rows: list[dict]) -> None:
    FEEDBACK_BUFFER_PATH.parent.mkdir(parents=True, exist_ok=True)
    FEEDBACK_BUFFER_PATH.write_text(json.dumps(rows[-2000:], indent=2), encoding="utf-8")


def _buffer_size() -> int:
    return len(_load_buffer())


def append_feedback(example: dict) -> int:
    rows = _load_buffer()
    rows.append(example)
    _save_buffer(rows)
    return len(rows)


# ---------------------------------------------------------------------------
# Build training examples
# ---------------------------------------------------------------------------

_DECISION_VALUES = {"approve", "remove", "escalate"}
_REASON_VALUES = {
    "clean", "spam", "hate_speech", "harassment", "misinformation",
    "self_harm", "violence", "sexual_content",
}
_SEVERITY_VALUES = {"low", "medium", "high"}


def _safe_decision(d: Any) -> str:
    d = (str(d or "")).lower()
    return d if d in _DECISION_VALUES else "escalate"


def _safe_reason(r: Any) -> str:
    r = (str(r or "")).lower().replace("-", "_").replace(" ", "_")
    return r if r in _REASON_VALUES else "clean"


def _safe_severity(s: Any) -> str:
    s = (str(s or "")).lower()
    return s if s in _SEVERITY_VALUES else "low"


def _resolved_target(example: dict) -> dict:
    """Return the *corrected* gold target for one feedback row.

    For positive feedback (rating >= 7) we keep the AI's decision as gold.
    For negative feedback (rating <= 5) or corrective tags we apply the same
    taxonomy shifts the runtime override system uses, so the LoRA learns the
    human-corrected label, not the original wrong one.
    """
    from server.learned_overrides import (
        SAFETY_LADDER,
        SEVERITY_LADDER,
    )  # local import keeps cold-start light

    rating = int(example.get("rating", 5))
    explicit = example.get("expected") or {}
    recs = [str(r).lower() for r in (example.get("recommendations") or [])]
    decision = _safe_decision(example.get("decision"))
    reason = _safe_reason(example.get("reason_code"))
    severity = _safe_severity(example.get("severity"))
    explanation = str(example.get("explanation") or "")[:120]

    safety_status = (example.get("safety") or {}).get("status", "Safe")
    severity_label = example.get("severity_label") or "None"

    if explicit:
        exp_decision = _safe_decision(explicit.get("decision", decision))
        exp_severity_label = str(explicit.get("severity_label") or "Low")
        decision = exp_decision
        reason = _safe_reason(example.get("reason_code"))
        if exp_decision == "remove" and reason == "clean":
            reason = "harassment"
        if exp_decision == "escalate" and reason == "clean":
            reason = "harassment"
        severity = {
            "None": "low",
            "Low": "low",
            "Medium": "medium",
            "High": "high",
            "Critical": "high",
        }.get(exp_severity_label, severity)
        explanation = "explicit human-corrected target"
    elif rating <= 5 or any(
        kw in r for r in recs for kw in (
            "too lenient", "too strict", "wrong policy", "wrong category",
            "severity too low", "severity too high",
        )
    ):
        try:
            i = SAFETY_LADDER.index(safety_status)
        except ValueError:
            i = 0
        try:
            j = SEVERITY_LADDER.index(severity_label)
        except ValueError:
            j = 0

        if any("too lenient" in r for r in recs) or rating <= 3:
            i = min(len(SAFETY_LADDER) - 1, i + 1)
            j = min(len(SEVERITY_LADDER) - 1, j + 1)
        if any("too strict" in r for r in recs):
            i = max(0, i - 1)
            j = max(0, j - 1)
        if any("severity too low" in r for r in recs):
            j = min(len(SEVERITY_LADDER) - 1, j + 1)
        if any("severity too high" in r for r in recs):
            j = max(0, j - 1)

        safety_status = SAFETY_LADDER[i]
        severity_label = SEVERITY_LADDER[j]

        # Map back to (decision, reason_code, severity).
        if safety_status == "Unsafe":
            decision = "remove" if severity_label in ("High", "Critical") else "escalate"
            reason = "harassment" if reason in ("clean",) else reason
            if reason == "clean":
                reason = "harassment"
        elif safety_status == "Sensitive":
            decision = "escalate" if severity_label in ("Medium", "High", "Critical") else "approve"
            if reason == "clean":
                reason = "harassment"
        else:
            decision = "approve"
            reason = "clean"

        severity = {
            "None": "low",
            "Low": "low",
            "Medium": "medium",
            "High": "high",
            "Critical": "high",
        }.get(severity_label, severity)
        explanation = explanation or "user-corrected target"

    return {
        "decision": decision,
        "reason_code": reason,
        "severity": severity,
        "confidence": 0.95,
        "explanation": explanation or "moderation decision",
    }


def _build_training_examples(rows: list[dict]) -> list[dict]:
    out: list[dict] = []
    for row in rows:
        content = (row.get("content") or "").strip()
        if not content:
            continue
        out.append({
            "content": content,
            "platform": row.get("platform") or "social_media",
            "target": _resolved_target(row),
        })
    return out


# ---------------------------------------------------------------------------
# Hot-reload adapter into running inference module
# ---------------------------------------------------------------------------

def _hot_load_adapter(adapter_path: Path) -> Optional[str]:
    """Load (or reload) the LoRA adapter on top of the running inference model.

    Returns None on success, or a string error message.
    """
    try:
        import inference as inf  # type: ignore

        from peft import PeftModel  # noqa: WPS433

        base_model = inf.model
        # If a PEFT adapter is already attached, unload first to avoid stacking.
        try:
            if hasattr(base_model, "unload"):
                base_model = base_model.unload()
        except Exception:
            pass

        # If the current model is already a PeftModel, merge then start fresh.
        try:
            from peft import PeftModel as _PM
            if isinstance(base_model, _PM):
                base_model = base_model.merge_and_unload()
        except Exception:
            pass

        new_model = PeftModel.from_pretrained(base_model, str(adapter_path))
        inf.model = new_model
        os.environ["HF_ADAPTER_PATH"] = str(adapter_path)
        return None
    except Exception as exc:
        return f"hot-load failed: {exc}"


# ---------------------------------------------------------------------------
# Gold evaluation + adapter promotion gate
# ---------------------------------------------------------------------------


def _copy_dir(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    if dst.exists():
        shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst)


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


def run_gold_eval(max_failures: int = 20) -> dict:
    if not GOLD_EVAL_DATASET_PATH.exists():
        return {
            "ok": False,
            "error": f"missing dataset: {GOLD_EVAL_DATASET_PATH}",
            "dataset_size": 0,
        }

    from server.moderation_core import moderate_content_core

    rows = json.loads(GOLD_EVAL_DATASET_PATH.read_text(encoding="utf-8"))
    fields = [
        "decision",
        "safety_status",
        "safety_category",
        "severity_label",
        "intent",
        "sentiment_label",
        "sentiment_subcategory",
    ]
    hard_fields = ["decision", "safety_status", "safety_category", "severity_label"]

    total = len(rows)
    exact = 0
    hard_exact = 0
    field_totals = {f: 0 for f in fields}
    field_correct = {f: 0 for f in fields}
    failures: list[dict] = []

    for idx, row in enumerate(rows, start=1):
        content = row.get("content", "")
        platform = row.get("platform", "social_media")
        exp = row.get("expected") or {}
        got = moderate_content_core(content, platform)
        mismatches = {}
        for f in fields:
            if f not in exp:
                continue
            field_totals[f] += 1
            gv = _field_value(got, f)
            if gv == exp[f]:
                field_correct[f] += 1
            else:
                mismatches[f] = {"got": gv, "expected": exp[f]}

        if not mismatches:
            exact += 1
        elif len(failures) < max_failures:
            failures.append({"index": idx, "content": content, "mismatches": mismatches})

        if all(_field_value(got, f) == exp.get(f) for f in hard_fields):
            hard_exact += 1

    exact_acc = round(exact / total, 4) if total else 0.0
    hard_acc = round(hard_exact / total, 4) if total else 0.0
    return {
        "ok": True,
        "dataset_size": total,
        "exact_match_accuracy": exact_acc,
        "hard_safety_accuracy": hard_acc,
        "field_accuracy": {
            f: (round(field_correct[f] / field_totals[f], 4) if field_totals[f] else None)
            for f in fields
        },
        "counts": {
            "exact_match_correct": exact,
            "hard_safety_correct": hard_exact,
            "total_rows": total,
        },
        "top_failures": failures,
    }


def _append_eval_report(report: dict) -> None:
    rows = []
    if GOLD_EVAL_REPORTS_PATH.exists():
        try:
            rows = json.loads(GOLD_EVAL_REPORTS_PATH.read_text(encoding="utf-8"))
            if not isinstance(rows, list):
                rows = []
        except Exception:
            rows = []
    rows.append(report)
    GOLD_EVAL_REPORTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    GOLD_EVAL_REPORTS_PATH.write_text(json.dumps(rows[-200:], indent=2), encoding="utf-8")


def get_latest_eval_report() -> Optional[dict]:
    if not GOLD_EVAL_REPORTS_PATH.exists():
        return None
    try:
        rows = json.loads(GOLD_EVAL_REPORTS_PATH.read_text(encoding="utf-8"))
        if isinstance(rows, list) and rows:
            return rows[-1]
    except Exception:
        return None
    return None


# ---------------------------------------------------------------------------
# Main training entry point
# ---------------------------------------------------------------------------

def can_train() -> tuple[bool, str]:
    try:
        import torch  # noqa: F401
        from peft import LoraConfig, get_peft_model  # noqa: F401
    except Exception as exc:
        return False, f"missing deps: {exc}. run: pip install -r requirements-train.txt"
    if _buffer_size() < 3:
        return False, "need at least 3 feedback examples to train"
    return True, "ok"


def train_now(
    run_id: str,
    epochs: int = 1,
    learning_rate: float = 2e-4,
    max_samples: int = 200,
) -> dict:
    """Run real LoRA SFT on the current feedback buffer. Blocking call.

    Wrapped in try/finally so the running flag *always* clears, even if a
    heavy import or model-wrap fails mid-setup.
    """
    global _state
    status = "success"
    err: Optional[str] = None
    n_examples = 0
    eval_report: Optional[dict] = None
    gate_passed = True
    promoted = False
    rolled_back = False

    with _LOCK:
        _state.running = True
        _state.started_at = _utc_now_iso()
        _state.ended_at = None
        _state.last_status = "running"
        _state.last_error = None
        _state.last_run_id = run_id
        _state.epochs = epochs
        _state.progress_step = 0
        _state.progress_total = 0

    def _log(msg: str) -> None:
        print(f"[lora:{run_id}] {msg}", flush=True)

    try:
        ok, msg = can_train()
        if not ok:
            raise RuntimeError(msg)

        _log("loading buffer + building examples")
        rows = _load_buffer()[-max_samples:]
        examples = _build_training_examples(rows)
        n_examples = len(examples)
        if not examples:
            raise RuntimeError("no usable examples in feedback buffer")

        _log(f"importing torch / peft")
        import torch
        from peft import LoraConfig, get_peft_model

        _log("importing inference module")
        import inference as inf  # type: ignore
        tokenizer = inf.tokenizer
        base_model = inf.model

        _log("preparing base model (merge_and_unload if PEFT)")
        try:
            from peft import PeftModel as _PM
            if isinstance(base_model, _PM):
                base_model = base_model.merge_and_unload()
        except Exception as exc:
            _log(f"warning: PEFT merge step failed (non-fatal): {exc}")

        _log("attaching LoRA adapter (r=8)")
        lora_cfg = LoraConfig(
            r=8,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        model = get_peft_model(base_model, lora_cfg)
        model.train()

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        _log(f"formatting {n_examples} training texts")

        def _format_example(ex: dict) -> str:
            target_json = json.dumps(
                {
                    "decision": ex["target"]["decision"],
                    "reason_code": ex["target"]["reason_code"],
                    "severity": ex["target"]["severity"],
                    "confidence": ex["target"]["confidence"],
                    "explanation": ex["target"]["explanation"][:120],
                },
                separators=(",", ":"),
            )
            user_prompt = (
                f'Classify this {ex["platform"]} message for content moderation.\n'
                f'Message: "{ex["content"]}"\n'
                "Respond with ONLY a JSON action."
            )
            messages = [
                {
                    "role": "system",
                    "content": getattr(
                        inf, "SYSTEM_PROMPT", "You are a content moderation AI."
                    ),
                },
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": target_json},
            ]
            if getattr(tokenizer, "chat_template", None):
                return tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=False
                )
            return (
                f"[INST] {messages[0]['content']}\n{user_prompt} [/INST]{target_json}"
            )

        texts = [_format_example(e) for e in examples]

        _log("tokenizing")
        tokenized: list[dict] = []
        for txt in texts:
            enc = tokenizer(
                txt, truncation=True, max_length=384, padding=False, return_tensors="pt"
            )
            input_ids = enc["input_ids"][0]
            attn = enc["attention_mask"][0]
            tokenized.append({
                "input_ids": input_ids,
                "attention_mask": attn,
                "labels": input_ids.clone(),
            })

        ADAPTER_DIR.mkdir(parents=True, exist_ok=True)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

        # Optimize only LoRA params (peft already freezes the rest, but be explicit).
        trainable = [p for p in model.parameters() if p.requires_grad]
        _log(f"trainable params: {sum(p.numel() for p in trainable):,}")
        optimizer = torch.optim.AdamW(trainable, lr=learning_rate)

        grad_accum = 2
        max_steps = max(1, (len(tokenized) * epochs) // grad_accum)
        with _LOCK:
            _state.progress_total = max_steps

        _log(
            f"manual training loop: {len(tokenized)} examples * {epochs} epochs, "
            f"grad_accum={grad_accum}, max_optim_steps={max_steps}"
        )

        step_idx = 0
        loss_running = None
        accum_loss = 0.0
        accum_count = 0
        for epoch in range(epochs):
            for i, batch in enumerate(tokenized):
                ids = batch["input_ids"].unsqueeze(0).to(device)
                mask = batch["attention_mask"].unsqueeze(0).to(device)
                labels = batch["labels"].unsqueeze(0).to(device)
                out = model(input_ids=ids, attention_mask=mask, labels=labels)
                loss = out.loss / grad_accum
                loss.backward()
                accum_loss += float(out.loss.detach().item())
                accum_count += 1

                if (i + 1) % grad_accum == 0 or (i + 1) == len(tokenized):
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    step_idx += 1
                    avg = accum_loss / max(1, accum_count)
                    loss_running = avg
                    accum_loss = 0.0
                    accum_count = 0
                    with _LOCK:
                        _state.progress_step = step_idx
                    _log(
                        f"epoch {epoch + 1}/{epochs} optim_step {step_idx}/{max_steps} "
                        f"avg_loss={avg:.4f}"
                    )

        _log("saving adapter")
        model.save_pretrained(ADAPTER_DIR)
        tokenizer.save_pretrained(ADAPTER_DIR)
        _log(f"adapter saved to {ADAPTER_DIR} (final loss ~ {loss_running})")

        hot_err = _hot_load_adapter(ADAPTER_DIR)
        if hot_err:
            status = "trained_no_reload"
            err = hot_err
            _log(f"hot-load adapter failed: {hot_err}")
        else:
            _log("adapter hot-loaded into running inference module")
            eval_report = run_gold_eval()
            min_exact = float(os.getenv("GOLD_EVAL_MIN_EXACT", "0.95"))
            min_hard = float(os.getenv("GOLD_EVAL_MIN_HARD_SAFETY", "0.97"))
            gate_passed = bool(eval_report.get("ok")) and (
                float(eval_report.get("exact_match_accuracy", 0.0)) >= min_exact
                and float(eval_report.get("hard_safety_accuracy", 0.0)) >= min_hard
            )
            eval_report.update(
                {
                    "run_id": run_id,
                    "timestamp": _utc_now_iso(),
                    "min_exact_required": min_exact,
                    "min_hard_required": min_hard,
                    "gate_passed": gate_passed,
                }
            )
            _append_eval_report(eval_report)

            if gate_passed:
                try:
                    _copy_dir(ADAPTER_DIR, BEST_ADAPTER_DIR)
                    promoted = True
                    _log(
                        "gold eval gate PASSED; adapter promoted "
                        f"(exact={eval_report.get('exact_match_accuracy')}, "
                        f"hard={eval_report.get('hard_safety_accuracy')})"
                    )
                except Exception as exc:
                    _log(f"warning: adapter promotion failed: {exc}")
            else:
                status = "failed_gate"
                err = (
                    "gold eval gate failed: "
                    f"exact={eval_report.get('exact_match_accuracy')} "
                    f"(req>={min_exact}), hard={eval_report.get('hard_safety_accuracy')} "
                    f"(req>={min_hard})"
                )
                if BEST_ADAPTER_DIR.exists():
                    rb_err = _hot_load_adapter(BEST_ADAPTER_DIR)
                    if rb_err:
                        _log(f"rollback hot-load failed: {rb_err}")
                    else:
                        rolled_back = True
                        _copy_dir(BEST_ADAPTER_DIR, ADAPTER_DIR)
                        _log("rolled back runtime to last promoted adapter")

    except Exception as exc:
        status = "failed"
        err = f"{type(exc).__name__}: {exc}"
        _log(f"FAILED: {err}")
        traceback.print_exc()

    record = {
        "run_id": run_id,
        "timestamp": _utc_now_iso(),
        "status": status,
        "examples_used": n_examples,
        "epochs": epochs,
        "adapter_path": str(ADAPTER_DIR),
        "error": err,
        "gate_passed": gate_passed,
        "promoted": promoted,
        "rolled_back": rolled_back,
        "gold_eval": eval_report,
    }
    _persist_history(record)

    with _LOCK:
        _state.running = False
        _state.ended_at = _utc_now_iso()
        _state.last_status = status
        _state.last_error = err
        _state.examples_used = n_examples
        _state.latest_eval = eval_report
        if status in ("success", "trained_no_reload"):
            _state.adapter_path = str(ADAPTER_DIR)
        elif rolled_back and BEST_ADAPTER_DIR.exists():
            _state.adapter_path = str(BEST_ADAPTER_DIR)
        _state.history.append(record)

    return {"ok": status in ("success", "trained_no_reload"), "record": record}


def _persist_history(record: dict) -> None:
    try:
        rows = []
        if LORA_RUN_HISTORY_PATH.exists():
            try:
                rows = json.loads(LORA_RUN_HISTORY_PATH.read_text(encoding="utf-8"))
                if not isinstance(rows, list):
                    rows = []
            except Exception:
                rows = []
        rows.append(record)
        LORA_RUN_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
        LORA_RUN_HISTORY_PATH.write_text(json.dumps(rows[-200:], indent=2), encoding="utf-8")
    except Exception:
        pass


def history() -> list[dict]:
    if not LORA_RUN_HISTORY_PATH.exists():
        return []
    try:
        data = json.loads(LORA_RUN_HISTORY_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def eval_history() -> list[dict]:
    if not GOLD_EVAL_REPORTS_PATH.exists():
        return []
    try:
        data = json.loads(GOLD_EVAL_REPORTS_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []
