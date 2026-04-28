"""Persisted user-feedback overrides for the rich moderation classifier.

When the user rates a moderation as wrong (low rating + corrective tags), we
store a target classification keyed by phrase signatures of that comment.
Subsequent moderation calls consult this store *before* the rule engine, so
the same / similar phrasing classifies the way the user taught it.

Storage: ``results/learned_overrides.json``
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any, Optional

_PATH = Path(__file__).resolve().parent.parent / "results" / "learned_overrides.json"
_LOCK = threading.Lock()

SAFETY_LADDER = ["Safe", "Sensitive", "Unsafe"]
SEVERITY_LADDER = ["None", "Low", "Medium", "High", "Critical"]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", "", (text or "").lower())).strip()


def _signatures(text: str) -> list[str]:
    n = _normalize(text)
    sigs: list[str] = []
    if n:
        sigs.append(n)
        tokens = n.split()
        if len(tokens) >= 3:
            for i in range(len(tokens) - 2):
                sigs.append(" ".join(tokens[i : i + 3]))
    return sigs


def _load() -> dict:
    if not _PATH.exists():
        return {"overrides": {}, "count": 0}
    try:
        data = json.loads(_PATH.read_text(encoding="utf-8"))
        data.setdefault("overrides", {})
        data["count"] = len(data["overrides"])
        return data
    except Exception:
        return {"overrides": {}, "count": 0}


def _save(data: dict) -> None:
    _PATH.parent.mkdir(parents=True, exist_ok=True)
    _PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")


def overrides_count() -> int:
    return _load().get("count", 0)


_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "i", "im", "ive", "id", "ill", "you", "your", "youre", "youve", "he", "she",
    "we", "they", "this", "that", "these", "those", "of", "in", "on", "at", "to",
    "for", "and", "or", "but", "with", "as", "it", "its", "do", "does", "did",
    "have", "has", "had", "so", "if", "not", "no", "yes", "me", "my", "our",
    "us", "him", "her", "them", "their",
}


def _content_tokens(text: str) -> set[str]:
    """Return non-stopword tokens for fuzzy matching."""
    norm = _normalize(text)
    return {t for t in norm.split() if t and t not in _STOPWORDS and len(t) > 2}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def find_override(content: str, *, fuzzy_threshold: float = 0.6) -> Optional[dict[str, Any]]:
    """Return a learned override matching this content.

    Resolution order (each more permissive than the last):
      1. Exact normalized phrase match (or any 3-gram signature match).
      2. Substring match in either direction (key ⊂ content or content ⊂ key).
      3. Fuzzy content-token Jaccard overlap >= ``fuzzy_threshold``. The
         override with the highest overlap (and highest "explicit" priority,
         then highest confidence_boost) wins.
    """
    data = _load()
    overrides = data.get("overrides", {})
    if not overrides:
        return None

    sigs = _signatures(content)

    for sig in sigs:
        hit = overrides.get(sig)
        if hit:
            return hit

    if not sigs:
        return None
    norm = sigs[0]

    for key, val in overrides.items():
        if not key:
            continue
        if key in norm or norm in key:
            return val

    content_tokens = _content_tokens(content)
    if len(content_tokens) < 2:
        return None

    best: Optional[dict[str, Any]] = None
    best_score = 0.0
    for key, val in overrides.items():
        if not key or len(key) < 4:
            continue
        key_tokens = _content_tokens(key)
        if len(key_tokens) < 2:
            continue
        score = _jaccard(content_tokens, key_tokens)
        if score < fuzzy_threshold:
            continue
        priority = score
        if val.get("explicit"):
            priority += 0.05
        priority += 0.01 * float(val.get("confidence_boost") or 0.0)
        if priority > best_score:
            best_score = priority
            best = val
    if best is not None:
        out = dict(best)
        out["fuzzy_match_score"] = round(best_score, 3)
        return out
    return None


def apply_override_to_result(result: dict[str, Any], ov: dict[str, Any]) -> dict[str, Any]:
    """Return a new moderation result with override fields applied."""
    out = dict(result)
    sentiment = dict(out.get("sentiment") or {})
    safety = dict(out.get("safety") or {})

    if ov.get("sentiment_label"):
        sentiment["label"] = ov["sentiment_label"]
    if ov.get("sentiment_subcategory"):
        sentiment["subcategory"] = ov["sentiment_subcategory"]
    if ov.get("safety_status"):
        safety["status"] = ov["safety_status"]
    if ov.get("safety_category"):
        safety["category"] = ov["safety_category"]
    if ov.get("severity_label"):
        out["severity_label"] = ov["severity_label"]
    if ov.get("intent"):
        out["intent"] = ov["intent"]
    if ov.get("decision"):
        out["decision"] = ov["decision"]
    out["sentiment"] = sentiment
    out["safety"] = safety
    out["severity"] = (out.get("severity_label") or "Low").lower() if out.get("severity_label") != "None" else "low"
    if ov.get("confidence_boost"):
        out["confidence"] = float(ov["confidence_boost"])
    out["learned_from_feedback"] = True
    out["learned_meta"] = {
        "last_rating": ov.get("last_rating"),
        "source_post_id": ov.get("learned_from"),
        "matched": True,
    }
    out["explanation"] = (
        f"[learned from prior feedback] "
        f"Sentiment {sentiment.get('label')} ({sentiment.get('subcategory')}); "
        f"safety {safety.get('status')} - {safety.get('category')}; "
        f"severity {out.get('severity_label')}; intent {out.get('intent')}."
    )
    out["reasoning_steps"] = [
        "Lookup user-corrected memory",
        f"Applied learned override -> {safety.get('status')}/{safety.get('category')}",
        f"Severity locked -> {out.get('severity_label')}",
        f"Intent locked -> {out.get('intent')}",
        f"Decision applied -> {out.get('decision')}",
    ]
    out["thinking_summary"] = (
        f"This phrasing was previously corrected by a human reviewer; "
        f"applying their learned classification."
    )
    return out


def record_correction(
    content: str,
    original: dict[str, Any],
    feedback: dict[str, Any],
) -> Optional[dict[str, Any]]:
    """Derive an override from human feedback and persist it.

    Returns the override that was stored, or None if no correction was needed.
    """
    rating = int(feedback.get("rating") or 5)
    explicit = feedback.get("expected") or {}
    recs = [str(r).lower() for r in (feedback.get("recommendations") or [])]

    has_too_lenient = any("too lenient" in r for r in recs)
    has_too_strict = any("too strict" in r for r in recs)
    has_wrong_cat = any("wrong" in r and "categor" in r for r in recs)
    has_sev_low = any("severity too low" in r for r in recs)
    has_sev_high = any("severity too high" in r for r in recs)
    needs_clearer = any("clearer" in r or "explanation" in r for r in recs)

    corrective = (
        has_too_lenient
        or has_too_strict
        or has_wrong_cat
        or has_sev_low
        or has_sev_high
    )

    # No correction signal at all -> nothing to learn (positive runs only update metrics).
    if not corrective and rating >= 6:
        return None
    # Mildly low rating with no specific tag — reinforce a small severity bump.
    if not corrective and rating <= 5:
        has_too_lenient = True

    target = {
        "safety_status": (original.get("safety") or {}).get("status", "Safe"),
        "safety_category": (original.get("safety") or {}).get("category", "Clean"),
        "severity_label": original.get("severity_label", "None"),
        "intent": original.get("intent", "Inform/Explain"),
        "decision": original.get("decision", "approve"),
        "sentiment_label": (original.get("sentiment") or {}).get("label", "Neutral"),
        "sentiment_subcategory": (original.get("sentiment") or {}).get(
            "subcategory", "Statement/Factual"
        ),
    }

    # Explicit supervision from UI takes highest precedence.
    if explicit:
        target.update(
            {
                "decision": explicit.get("decision") or target["decision"],
                "safety_status": explicit.get("safety_status") or target["safety_status"],
                "safety_category": explicit.get("safety_category") or target["safety_category"],
                "severity_label": explicit.get("severity_label") or target["severity_label"],
                "intent": explicit.get("intent") or target["intent"],
                "sentiment_label": explicit.get("sentiment_label") or target["sentiment_label"],
                "sentiment_subcategory": explicit.get("sentiment_subcategory") or target["sentiment_subcategory"],
            }
        )
        target["confidence_boost"] = 0.97
        target["last_rating"] = rating
        target["learned_from"] = feedback.get("post_id")
        target["needs_clearer_explanation"] = needs_clearer
        target["explicit"] = True
        with _LOCK:
            data = _load()
            overrides = data.setdefault("overrides", {})
            for sig in _signatures(content):
                overrides[sig] = target
            data["count"] = len(overrides)
            _save(data)
        return target

    def _shift_safety(d: int) -> None:
        try:
            i = SAFETY_LADDER.index(target["safety_status"])
        except ValueError:
            i = 0
        i = max(0, min(len(SAFETY_LADDER) - 1, i + d))
        target["safety_status"] = SAFETY_LADDER[i]

    def _shift_severity(d: int) -> None:
        try:
            i = SEVERITY_LADDER.index(target["severity_label"])
        except ValueError:
            i = 0
        i = max(0, min(len(SEVERITY_LADDER) - 1, i + d))
        target["severity_label"] = SEVERITY_LADDER[i]

    if has_too_lenient:
        _shift_safety(+1)
        _shift_severity(+1)
    if has_too_strict:
        _shift_safety(-1)
        _shift_severity(-1)
    if has_sev_low:
        _shift_severity(+1)
    if has_sev_high:
        _shift_severity(-1)

    # If user flagged wrong category, refine category + intent based on the shifted status.
    if has_wrong_cat or has_too_lenient:
        if target["safety_status"] == "Sensitive" and target["safety_category"] in (
            "Clean",
            "Casual/social",
            "Harmless conversation",
        ):
            target["safety_category"] = "Controversial opinion"
            target["intent"] = "Provocation"
        elif target["safety_status"] == "Unsafe" and target["safety_category"] in (
            "Clean",
            "Casual/social",
            "Harmless conversation",
            "Mild profanity",
            "Controversial opinion",
        ):
            target["safety_category"] = "Harassment/Bullying"
            target["intent"] = "Threaten" if "watch" in content.lower() else "Harassment"

    # Map back to decision based on (status, severity).
    status = target["safety_status"]
    sev = target["severity_label"]
    if status == "Unsafe":
        target["decision"] = "remove" if sev in ("High", "Critical") else "escalate"
    elif status == "Sensitive":
        target["decision"] = "escalate" if sev in ("Medium", "High", "Critical") else "approve"
    else:
        target["decision"] = "approve"

    target["confidence_boost"] = 0.95 if rating <= 3 else 0.85 if rating <= 5 else 0.75
    target["last_rating"] = rating
    target["learned_from"] = feedback.get("post_id")
    target["needs_clearer_explanation"] = needs_clearer

    with _LOCK:
        data = _load()
        overrides = data.setdefault("overrides", {})
        for sig in _signatures(content):
            overrides[sig] = target
        data["count"] = len(overrides)
        _save(data)
    return target
