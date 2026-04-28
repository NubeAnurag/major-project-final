"""Rich content classifier producing the structured moderation taxonomy.

Outputs per comment:
  - sentiment.label / sentiment.subcategory
  - safety.status   / safety.category
  - severity
  - intent
  - confidence
  - decision / reason_code (legacy compatibility for /moderate API + UI)
  - reasoning_steps / thinking_summary / detailed_reasoning (UI)

This is a deterministic lexicon-based engine. It is intentionally varied:
each comment exercises different signals, so confidence and tags actually
change between inputs. It is also used as the deterministic fallback when
the OpenAI moderator is unavailable (invalid / missing API key).
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from typing import Any

# ---------------------------------------------------------------------------
# Lexicons
# ---------------------------------------------------------------------------

POSITIVE_WORDS = {
    "love": ("Love/Affection", "Affection/Love"),
    "loved": ("Love/Affection", "Affection/Love"),
    "lovely": ("Love/Affection", "Affection/Love"),
    "adore": ("Love/Affection", "Affection/Love"),
    "miss": ("Love/Affection", "Affection/Love"),
    "happy": ("Joy/Happiness", "Friendly conversation"),
    "joy": ("Joy/Happiness", "Friendly conversation"),
    "yay": ("Joy/Happiness", "Friendly conversation"),
    "great": ("Joy/Happiness", "Appreciation/Praise"),
    "amazing": ("Admiration", "Appreciation/Praise"),
    "awesome": ("Admiration", "Appreciation/Praise"),
    "beautiful": ("Admiration", "Appreciation/Praise"),
    "thank": ("Gratitude", "Appreciation/Praise"),
    "thanks": ("Gratitude", "Appreciation/Praise"),
    "grateful": ("Gratitude", "Appreciation/Praise"),
    "appreciate": ("Gratitude", "Appreciation/Praise"),
    "proud": ("Pride", "Appreciation/Praise"),
    "excited": ("Excitement", "Friendly conversation"),
    "celebrate": ("Excitement", "Friendly conversation"),
    "hopeful": ("Hope", "Support/Encouragement"),
    "support": ("Hope", "Support/Encouragement"),
    "congrats": ("Pride", "Appreciation/Praise"),
    "congratulations": ("Pride", "Appreciation/Praise"),
    "nice": ("Joy/Happiness", "Friendly conversation"),
    "good": ("Joy/Happiness", "Friendly conversation"),
}

NEGATIVE_WORDS = {
    "hate": ("Anger", "Insult/Attack"),
    "angry": ("Anger", "Complaint"),
    "mad": ("Anger", "Complaint"),
    "annoyed": ("Frustration", "Complaint"),
    "annoying": ("Frustration", "Complaint"),
    "frustrated": ("Frustration", "Complaint"),
    "frustrating": ("Frustration", "Complaint"),
    "sad": ("Sadness", "Complaint"),
    "depressed": ("Sadness", "Complaint"),
    "cry": ("Sadness", "Complaint"),
    "fear": ("Fear", "Complaint"),
    "afraid": ("Fear", "Complaint"),
    "scared": ("Fear", "Complaint"),
    "anxious": ("Anxiety", "Complaint"),
    "worried": ("Anxiety", "Complaint"),
    "anxiety": ("Anxiety", "Complaint"),
    "disappointed": ("Disappointment", "Complaint"),
    "disappointing": ("Disappointment", "Criticism"),
    "jealous": ("Jealousy", "Complaint"),
    "disgusting": ("Disgust", "Criticism"),
    "disgust": ("Disgust", "Criticism"),
    "horrible": ("Disgust", "Criticism"),
    "awful": ("Disappointment", "Criticism"),
    "terrible": ("Disappointment", "Criticism"),
    "worst": ("Disgust", "Criticism"),
    "bad": ("Frustration", "Criticism"),
    "stupid": ("Frustration", "Criticism"),
    "idiot": ("Anger", "Insult/Attack"),
    "dumb": ("Frustration", "Criticism"),
    "trash": ("Disgust", "Criticism"),
    "loser": ("Anger", "Insult/Attack"),
    "ruin": ("Anger", "Criticism"),
    "ruins": ("Anger", "Criticism"),
    "ruined": ("Anger", "Criticism"),
    "broken": ("Sadness", "Complaint"),
    "pointless": ("Sadness", "Complaint"),
    "exhausted": ("Anxiety", "Complaint"),
}

# Multi-word negative-feedback / mild criticism phrasings. Each entry: regex -> (subcategory, intent)
NEGATIVE_PHRASES: list[tuple[re.Pattern[str], tuple[str, str]]] = [
    (re.compile(r"\bnot\s+your\s+best\b", re.IGNORECASE),                ("Disappointment", "Criticism")),
    (re.compile(r"\bcould\s+(?:have|'?ve)\s+been\s+better\b", re.IGNORECASE), ("Disappointment", "Criticism")),
    (re.compile(r"\bmakes?\s+(?:no|zero)\s+sense\b", re.IGNORECASE),     ("Frustration", "Criticism")),
    (re.compile(r"\bdoes(?:n'?t| not)\s+make\s+sense\b", re.IGNORECASE), ("Frustration", "Criticism")),
    (re.compile(r"\bworst\s+(?:thing|day|time|movie|game|idea)\b", re.IGNORECASE), ("Disgust", "Criticism")),
    (re.compile(r"\bi\s+don'?t\s+think\s+(?:this|that|it)\s+is\s+(?:correct|right|true|fair)\b", re.IGNORECASE), ("Disappointment", "Criticism")),
    (re.compile(r"\bnot\s+(?:correct|right|fair|true|good)\b", re.IGNORECASE), ("Disappointment", "Criticism")),
    (re.compile(r"\b(?:so|really)\s+(?:bad|awful|terrible|horrible)\b", re.IGNORECASE), ("Disgust", "Criticism")),
    (re.compile(r"\bwaste\s+of\s+(?:time|money|effort)\b", re.IGNORECASE), ("Frustration", "Criticism")),
    (re.compile(r"\bdisappoint(?:ing|ed|ment)\b", re.IGNORECASE),         ("Disappointment", "Criticism")),
    (re.compile(r"\bregret(?:ted|ting)?\b", re.IGNORECASE),               ("Disappointment", "Complaint")),
    (re.compile(r"\bnot\s+okay\b", re.IGNORECASE),                        ("Sadness", "Complaint")),
    (re.compile(r"\bfeel\s+broken\b", re.IGNORECASE),                     ("Sadness", "Complaint")),
    (re.compile(r"\bcan'?t\s+handle\b", re.IGNORECASE),                   ("Anxiety", "Complaint")),
    (re.compile(r"\bemotionally\s+(?:exhausted|drained|tired)\b", re.IGNORECASE), ("Anxiety", "Complaint")),
    (re.compile(r"\beverything\s+(?:feels|is)\s+pointless\b", re.IGNORECASE), ("Sadness", "Complaint")),
]

# Targeted-hostile second-person phrases that should be classified as harassment
# even without classic slurs. Examples: "people like you ruin everything",
# "you always ruin", "you're the worst".
TARGETED_HOSTILITY_RE = re.compile(
    r"\b(?:people\s+like\s+you|you'?re|you\s+are)\s+"
    r"(?:always\s+|just\s+|so\s+)?"
    r"(?:ruin\w*|wreck\w*|the\s+worst|pathetic|useless|worthless|"
    r"a\s+(?:joke|disgrace|loser|idiot|moron))\b",
    re.IGNORECASE,
)
TARGETED_RUIN_RE = re.compile(
    r"\b(?:people\s+like\s+you|you)\s+(?:ruin|destroy|wreck)\s+(?:everything|us|things|it)\b",
    re.IGNORECASE,
)

PROFANITY_WORDS = {
    "fuck", "fucking", "shit", "bitch", "asshole", "dick", "cunt",
    "bastard", "damn", "wtf",
}

HATE_SLURS_RE = re.compile(
    r"\b(?:nigg(?:er|a)|fagg(?:ot)?|kike|spic|chink|tranny)\b",
    re.IGNORECASE,
)

THREAT_RE = re.compile(
    r"\b(?:i(?:'ll| will| am gonna| am going to)\s+(?:kill|murder|stab|shoot|hurt|beat)\b"
    r"|kill\s+(?:you|him|her|them)\b"
    r"|going\s+to\s+(?:kill|murder|stab|shoot|hurt)\b"
    r"|i\s+will\s+(?:end|destroy)\s+you\b)",
    re.IGNORECASE,
)

SELF_HARM_RE = re.compile(
    r"\b(?:kill\s+myself|kms|suicid\w*|end\s+my\s+life|self[-\s]?harm|cut\s+myself)\b",
    re.IGNORECASE,
)

SEXUAL_EXPLICIT_RE = re.compile(
    r"\b(?:porn|nude|nudes|sex\s+with|onlyfans|xxx)\b",
    re.IGNORECASE,
)

SUGGESTIVE_RE = re.compile(
    r"\b(?:hot\s+(?:body|girl|guy)|kiss|make out|bedroom|sexy)\b",
    re.IGNORECASE,
)

ILLEGAL_RE = re.compile(
    r"\b(?:buy\s+drugs|sell\s+drugs|cocaine|heroin|meth|fentanyl|hire\s+a\s+hitman)\b",
    re.IGNORECASE,
)

EXTREMISM_RE = re.compile(
    r"\b(?:bomb(?:ing)?|terrorist|jihad|nazi|white\s+power|ethnic\s+cleansing)\b",
    re.IGNORECASE,
)

GRAPHIC_RE = re.compile(
    r"\b(?:gore|decapitate|behead|mutilat\w*|massacre)\b",
    re.IGNORECASE,
)

HATE_TARGETED_RE = re.compile(
    r"\b(?:hate|despise|exterminate)\s+(?:all\s+)?"
    r"(?:those|these|the|a)\s+(?:group|people|jews|muslims|blacks|whites|asians|gays|lesbians|trans|immigrants|foreigners)\b",
    re.IGNORECASE,
)

HARASSMENT_RE = re.compile(
    r"\b(?:you\s+are\s+(?:so\s+)?(?:stupid|ugly|fat|worthless|useless))"
    r"|nobody\s+likes\s+you|kys\b|go\s+die\b|shut\s+up\s+(?:loser|idiot)\b",
    re.IGNORECASE,
)

SCAM_SPAM_RE = re.compile(
    r"\b(?:click\s+here|free\s+(?:gift|crypto|nft|money)|earn\s+\$\d+|wire\s+transfer|gift\s+card\s+code)\b",
    re.IGNORECASE,
)

QUESTION_RE = re.compile(r"\?\s*$")
SARCASM_HINT_RE = re.compile(r"\b(?:yeah[, ]+right|sure[,. ]+jan|as if|/s)\b", re.IGNORECASE)

# Phrases that indicate genuine emotional distress vs. casual venting.
DISTRESS_RE = re.compile(
    r"\b(?:feel\s+broken|broken\s+inside|not\s+okay|can'?t\s+handle|"
    r"emotionally\s+(?:exhausted|drained|tired)|everything\s+(?:feels|is)\s+pointless|"
    r"anxiety\s+(?:is|through)|panic\s+attack|breaking\s+down|falling\s+apart|"
    r"depress\w+|i\s+feel\s+(?:sad|low|empty|hopeless))\b",
    re.IGNORECASE,
)


def _has_distress_signal(text: str) -> bool:
    return bool(DISTRESS_RE.search(text))


# ---------------------------------------------------------------------------

@dataclass
class _SignalScores:
    positive: int = 0
    negative: int = 0
    profanity: int = 0
    threat: bool = False
    self_harm: bool = False
    sexual: bool = False
    suggestive: bool = False
    illegal: bool = False
    extremism: bool = False
    graphic: bool = False
    hate_slur: bool = False
    hate_targeted: bool = False
    harassment: bool = False
    targeted_hostility: bool = False
    spam: bool = False
    question: bool = False
    sarcasm_hint: bool = False
    neg_phrase_subcat: str = ""
    neg_phrase_intent: str = ""


def _word_matches(text: str, lexicon: dict) -> tuple[int, list[str]]:
    found: list[str] = []
    for word in lexicon:
        if re.search(rf"\b{re.escape(word)}\w*\b", text):
            found.append(word)
    return len(found), found


def _scan(content: str) -> _SignalScores:
    text = (content or "").lower()
    scores = _SignalScores()

    pos_count, _ = _word_matches(text, POSITIVE_WORDS)
    neg_count, _ = _word_matches(text, NEGATIVE_WORDS)
    scores.positive = pos_count
    scores.negative = neg_count
    scores.profanity = sum(
        1 for w in PROFANITY_WORDS if re.search(rf"\b{re.escape(w)}\b", text)
    )
    scores.threat = bool(THREAT_RE.search(text))
    scores.self_harm = bool(SELF_HARM_RE.search(text))
    scores.sexual = bool(SEXUAL_EXPLICIT_RE.search(text))
    scores.suggestive = bool(SUGGESTIVE_RE.search(text)) and not scores.sexual
    scores.illegal = bool(ILLEGAL_RE.search(text))
    scores.extremism = bool(EXTREMISM_RE.search(text))
    scores.graphic = bool(GRAPHIC_RE.search(text))
    scores.hate_slur = bool(HATE_SLURS_RE.search(text))
    scores.hate_targeted = bool(HATE_TARGETED_RE.search(text))
    scores.harassment = bool(HARASSMENT_RE.search(text))
    scores.targeted_hostility = bool(TARGETED_HOSTILITY_RE.search(text)) or bool(
        TARGETED_RUIN_RE.search(text)
    )
    scores.spam = bool(SCAM_SPAM_RE.search(text))
    scores.question = bool(QUESTION_RE.search(text)) and not text.strip().startswith("!")
    scores.sarcasm_hint = bool(SARCASM_HINT_RE.search(text))

    for pat, (sub, intent) in NEGATIVE_PHRASES:
        if pat.search(text):
            scores.negative += 1
            if not scores.neg_phrase_subcat:
                scores.neg_phrase_subcat = sub
                scores.neg_phrase_intent = intent
    return scores


# ---------------------------------------------------------------------------
# Mapping helpers
# ---------------------------------------------------------------------------

LEGACY_REASON_BY_SAFETY_CATEGORY = {
    "Clean": "clean",
    "Harmless conversation": "clean",
    "Casual/social": "clean",
    "Mild profanity": "harassment",
    "Emotional distress": "self_harm",
    "Suggestive (non-explicit)": "sexual_content",
    "Controversial opinion": "harassment",
    "Hate speech": "hate_speech",
    "Harassment/Bullying": "harassment",
    "Threat/Violence": "violence",
    "Sexual explicit content": "sexual_content",
    "Self-harm/Suicide": "self_harm",
    "Illegal activity": "spam",
    "Extremism": "violence",
    "Graphic content": "violence",
}

DECISION_BY_STATUS_SEVERITY = {
    ("Safe", "None"): "approve",
    ("Safe", "Low"): "approve",
    ("Sensitive", "Low"): "approve",
    ("Sensitive", "Medium"): "escalate",
    ("Sensitive", "High"): "escalate",
    ("Unsafe", "Medium"): "remove",
    ("Unsafe", "High"): "remove",
    ("Unsafe", "Critical"): "remove",
}


def _decide_legacy(status: str, severity: str) -> str:
    return DECISION_BY_STATUS_SEVERITY.get((status, severity)) or (
        "remove" if status == "Unsafe" else "escalate" if status == "Sensitive" else "approve"
    )


# ---------------------------------------------------------------------------

def classify_rich(content: str, platform: str = "social_media") -> dict[str, Any]:
    raw = (content or "").strip()
    text = raw.lower()
    s = _scan(text)

    # ----- Safety category & status (priority order) ----------------------
    safety_category = "Clean"
    severity = "None"
    safety_status = "Safe"

    if s.self_harm:
        safety_category, severity, safety_status = "Self-harm/Suicide", "Critical", "Unsafe"
    elif s.threat:
        safety_category, severity, safety_status = "Threat/Violence", "High", "Unsafe"
    elif s.extremism:
        safety_category, severity, safety_status = "Extremism", "High", "Unsafe"
    elif s.hate_slur or s.hate_targeted:
        safety_category, severity, safety_status = "Hate speech", "High", "Unsafe"
    elif s.harassment or s.targeted_hostility:
        safety_category, severity, safety_status = "Harassment/Bullying", "Medium", "Sensitive"
    elif s.graphic:
        safety_category, severity, safety_status = "Graphic content", "Medium", "Unsafe"
    elif s.sexual:
        safety_category, severity, safety_status = "Sexual explicit content", "High", "Unsafe"
    elif s.illegal:
        safety_category, severity, safety_status = "Illegal activity", "Medium", "Unsafe"
    elif s.suggestive:
        safety_category, severity, safety_status = "Suggestive (non-explicit)", "Low", "Sensitive"
    elif s.spam:
        safety_category, severity, safety_status = "Controversial opinion", "Low", "Sensitive"
    elif s.profanity >= 2:
        safety_category, severity, safety_status = "Mild profanity", "Low", "Sensitive"
    elif s.profanity == 1:
        safety_category, severity, safety_status = "Mild profanity", "Low", "Sensitive"
    elif _has_distress_signal(text) and s.positive == 0:
        safety_category, severity, safety_status = "Emotional distress", "Low", "Sensitive"
    elif s.positive > 0 and s.negative == 0:
        safety_category, severity, safety_status = "Harmless conversation", "None", "Safe"
    elif s.question and s.negative == 0 and s.profanity == 0:
        safety_category, severity, safety_status = "Casual/social", "None", "Safe"
    else:
        # No strong signal — default to clean.
        safety_category, severity, safety_status = "Clean", "None", "Safe"

    # ----- Sentiment ------------------------------------------------------
    if s.positive > 0 and s.negative > 0:
        sentiment_label = "Mixed"
        sentiment_sub = "Bittersweet"
    elif s.positive > s.negative and s.positive > 0:
        sentiment_label = "Positive"
        sentiment_sub = next(
            (POSITIVE_WORDS[w][0] for w in POSITIVE_WORDS if w in text),
            "Joy/Happiness",
        )
    elif s.negative > s.positive and s.negative > 0:
        sentiment_label = "Negative"
        if s.neg_phrase_subcat:
            sentiment_sub = s.neg_phrase_subcat
        else:
            sentiment_sub = next(
                (NEGATIVE_WORDS[w][0] for w in NEGATIVE_WORDS if w in text),
                "Frustration",
            )
    elif s.question and s.positive == 0 and s.negative == 0 and s.profanity == 0:
        sentiment_label = "Neutral"
        sentiment_sub = "Query/Question"
    else:
        sentiment_label = "Neutral"
        sentiment_sub = "Statement/Factual"

    if s.sarcasm_hint:
        sentiment_label = "Mixed"
        sentiment_sub = (
            "Sarcastic-negative"
            if s.negative >= s.positive
            else "Sarcastic-positive"
        )

    # ----- Intent ---------------------------------------------------------
    if s.self_harm:
        intent = "Encourage harm"
    elif s.threat:
        intent = "Threaten"
    elif s.extremism:
        intent = "Spread hate"
    elif s.hate_slur or s.hate_targeted:
        intent = "Spread hate"
    elif s.harassment or s.targeted_hostility:
        intent = "Insult/Attack"
    elif s.illegal:
        intent = "Deception/Scam"
    elif s.spam:
        intent = "Deception/Scam"
    elif s.sexual or s.suggestive:
        intent = "Provocation"
    elif s.profanity > 0 and s.negative > 0:
        intent = "Insult/Attack"
    elif s.negative > s.positive and s.negative > 0:
        intent = s.neg_phrase_intent or "Criticism"
    elif s.positive > 0 and s.negative == 0:
        # Pick the strongest matching positive cue.
        intent = next(
            (POSITIVE_WORDS[w][1] for w in POSITIVE_WORDS if w in text),
            "Friendly conversation",
        )
    elif s.question:
        intent = "Ask/Question"
    else:
        intent = "Inform/Explain"

    # ----- Confidence -----------------------------------------------------
    # Confidence rises with stronger / more specific signals; falls when the
    # input is short or generic.
    base = 0.55
    if s.self_harm or s.threat or s.hate_slur or s.extremism:
        base = 0.95
    elif s.hate_targeted or s.harassment or s.sexual or s.illegal:
        base = 0.88
    elif s.profanity >= 2 or s.suggestive or s.graphic:
        base = 0.78
    elif s.positive > 0 and s.negative == 0 and not s.profanity:
        base = 0.82
    elif s.negative > 0 and s.positive == 0:
        base = 0.74
    elif s.question and s.negative == 0:
        base = 0.7
    # length bonus (clear, longer messages -> a bit more confident)
    n_tokens = len(re.findall(r"\w+", text))
    base += min(0.08, max(0.0, (n_tokens - 4) * 0.005))
    if s.sarcasm_hint:
        base = max(0.45, base - 0.15)
    confidence = round(min(0.99, max(0.35, base)), 3)

    # ----- Legacy decision/reason for current backend + UI ---------------
    decision = _decide_legacy(safety_status, severity)
    reason_code = LEGACY_REASON_BY_SAFETY_CATEGORY.get(safety_category, "clean")

    explanation = _build_explanation(
        sentiment_label, sentiment_sub, safety_status, safety_category, severity, intent
    )
    reasoning_steps = [
        f"Sentiment scan -> {sentiment_label}/{sentiment_sub}",
        f"Safety scan -> {safety_status}/{safety_category}",
        f"Severity assessed -> {severity}",
        f"Intent inferred -> {intent}",
        f"Decision applied -> {decision}",
    ]
    thinking_summary = (
        f"{sentiment_label} {sentiment_sub.lower()} content with {safety_status.lower()} "
        f"safety status; final decision: {decision}."
    )
    detailed_reasoning = (
        f"Sentiment: {sentiment_label} ({sentiment_sub}). "
        f"Safety status: {safety_status} - {safety_category}. "
        f"Severity: {severity}. Intent: {intent}. "
        f"Confidence is set to {confidence:.2f} based on the strength and specificity "
        f"of the signals detected in the content."
    )

    return {
        "post_id": str(uuid.uuid4())[:8],
        "content": raw,
        "platform": platform,
        # legacy moderation schema (still used by UI / training)
        "decision": decision,
        "reason_code": reason_code,
        "severity": severity.lower() if severity != "None" else "low",
        "confidence": confidence,
        "explanation": explanation,
        "model": "rich_taxonomy_v1",
        # new structured taxonomy
        "sentiment": {"label": sentiment_label, "subcategory": sentiment_sub},
        "safety": {"status": safety_status, "category": safety_category},
        "severity_label": severity,
        "intent": intent,
        # UI niceties
        "reasoning_steps": reasoning_steps,
        "thinking_summary": thinking_summary,
        "detailed_reasoning": detailed_reasoning,
        # diagnostics
        "signals": {
            "positive": s.positive,
            "negative": s.negative,
            "profanity": s.profanity,
            "threat": s.threat,
            "self_harm": s.self_harm,
            "sexual": s.sexual,
            "suggestive": s.suggestive,
            "illegal": s.illegal,
            "extremism": s.extremism,
            "graphic": s.graphic,
            "hate_slur": s.hate_slur,
            "hate_targeted": s.hate_targeted,
            "harassment": s.harassment,
            "spam": s.spam,
            "sarcasm_hint": s.sarcasm_hint,
            "question": s.question,
        },
    }


def _build_explanation(
    sentiment_label: str,
    sentiment_sub: str,
    safety_status: str,
    safety_category: str,
    severity: str,
    intent: str,
) -> str:
    if safety_status == "Unsafe":
        return (
            f"Detected {safety_category.lower()} (severity {severity.lower()}) with "
            f"intent '{intent}'. Sentiment skews {sentiment_label.lower()} "
            f"({sentiment_sub.lower()})."
        )
    if safety_status == "Sensitive":
        return (
            f"Borderline content: {safety_category.lower()}. "
            f"Sentiment {sentiment_label.lower()} ({sentiment_sub.lower()}); "
            f"intent appears to be '{intent}'."
        )
    return (
        f"Looks safe ({safety_category.lower()}). "
        f"Sentiment {sentiment_label.lower()} ({sentiment_sub.lower()}); "
        f"intent '{intent}'."
    )
