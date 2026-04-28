from __future__ import annotations

import os
from typing import Any


def _has_real_openai_key() -> bool:
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        return False
    if key.lower().startswith(("sk-your-", "replace_me", "your_")):
        return False
    return True


def _use_qwen_moderator() -> bool:
    return str(os.getenv("USE_QWEN_MODERATOR", "1")).strip().lower() in (
        "1",
        "true",
        "yes",
        "y",
    )


def _use_openai_moderator() -> bool:
    return _has_real_openai_key() and str(
        os.getenv("USE_OPENAI_MODERATOR", "0")
    ).strip().lower() in ("1", "true", "yes", "y")


def _qwen_action(content: str, platform: str) -> dict[str, Any] | None:
    """Return Qwen action JSON, or None if unavailable."""
    if not _use_qwen_moderator():
        return None
    try:
        import inference as inf  # type: ignore

        prompt = (
            f'Classify this {platform} message for moderation.\n'
            f'Message: "{content}"\n'
            "Respond with only JSON."
        )
        action = inf._call_llm(prompt)  # noqa: SLF001 - internal call in same project
        if isinstance(action, dict):
            return action
    except Exception:
        return None
    return None


def moderate_content_core(content: str, platform: str = "social_media") -> dict[str, Any]:
    """Shared moderation runtime used by HTTP API + evaluators.

    Priority:
      1) Learned override
      2) Rich taxonomy baseline
      3) Optional Qwen action merge
      4) Optional OpenAI action merge
    """
    from server.learned_overrides import apply_override_to_result, find_override
    from server.rich_classifier import classify_rich

    rich = classify_rich(content, platform)

    learned = find_override(content)
    if learned:
        return apply_override_to_result(rich, learned)

    # Merge Qwen action into the rich taxonomy object. Rich fields remain
    # source-of-truth for detailed taxonomy; Qwen can strengthen action-level
    # signal for risky content, but should not aggressively over-block safe chat.
    qwen = _qwen_action(content, platform)
    if qwen:
        merged = {**rich}
        rich_status = (rich.get("safety") or {}).get("status", "Safe")
        rich_safe = rich_status == "Safe"
        rich_sensitive = rich_status == "Sensitive"
        rich_decision = rich.get("decision", "approve")
        qwen_decision = qwen.get("decision")

        # Guardrails:
        #   1. Don't let Qwen flip clearly Safe content into remove/escalate.
        #   2. Don't let Qwen flip a rich "escalate" decision (Sensitive content)
        #      into remove or approve — preserve human-review escalations.
        #   3. Don't let Qwen downgrade Sensitive content to approve.
        allow_decision_override = True
        if rich_safe and qwen_decision in ("remove", "escalate"):
            allow_decision_override = False
        if rich_decision == "escalate" and qwen_decision in ("approve", "remove"):
            allow_decision_override = False
        if rich_sensitive and qwen_decision == "approve":
            allow_decision_override = False

        for key in ("reason_code", "severity", "confidence", "explanation"):
            if key in qwen and qwen[key] not in (None, ""):
                merged[key] = qwen[key]
        if allow_decision_override and qwen_decision in ("approve", "remove", "escalate"):
            merged["decision"] = qwen_decision

        merged["qwen_action"] = qwen
        merged["qwen_decision_applied"] = bool(allow_decision_override)
        merged["model"] = "rich_taxonomy_v1+qwen_sync"
        merged["fallback"] = False
        return merged

    if _use_openai_moderator():
        try:
            from env.moderator import moderate as openai_moderate

            ai = openai_moderate(content, platform)
            merged = {**rich, **{k: v for k, v in ai.items() if v not in (None, "")}}
            merged["sentiment"] = rich["sentiment"]
            merged["safety"] = rich["safety"]
            merged["severity_label"] = rich["severity_label"]
            merged["intent"] = rich["intent"]
            merged["model"] = ai.get("model") or rich["model"]
            merged["fallback"] = False
            return merged
        except Exception as exc:
            rich["fallback"] = True
            rich["fallback_error"] = str(exc)
            return rich

    return rich
