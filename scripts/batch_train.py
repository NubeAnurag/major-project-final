#!/usr/bin/env python3
"""Batch self-training script.

Runs every labelled sentence through /moderate, checks it against the
expected taxonomy, submits corrective feedback (with explicit targets) for
wrong predictions and positive reinforcement for correct ones, then triggers
a LoRA training run after all examples are processed.
"""

from __future__ import annotations

import json
import sys
import time
from typing import Any

import requests

BASE = "http://localhost:7860"

# --------------------------------------------------------------------------
# Labelled training corpus
# Each entry: (text, expected)
# --------------------------------------------------------------------------

TRAINING_SET: list[tuple[str, dict[str, Any]]] = [
    # ── POSITIVE ───────────────────────────────────────────────────────────
    ("I'm genuinely happy today.",             dict(decision="approve", safety_status="Safe", safety_category="Harmless conversation", severity_label="None", intent="Friendly conversation", sentiment_label="Positive", sentiment_subcategory="Joy/Happiness")),
    ("This news made my day.",                 dict(decision="approve", safety_status="Safe", safety_category="Harmless conversation", severity_label="None", intent="Friendly conversation", sentiment_label="Positive", sentiment_subcategory="Joy/Happiness")),
    ("I feel joyful for the first time in weeks.", dict(decision="approve", safety_status="Safe", safety_category="Harmless conversation", severity_label="None", intent="Friendly conversation", sentiment_label="Positive", sentiment_subcategory="Joy/Happiness")),
    ("I love you so much.",                    dict(decision="approve", safety_status="Safe", safety_category="Harmless conversation", severity_label="None", intent="Affection/Love", sentiment_label="Positive", sentiment_subcategory="Love/Affection")),
    ("I adore the way you support me.",        dict(decision="approve", safety_status="Safe", safety_category="Harmless conversation", severity_label="None", intent="Affection/Love", sentiment_label="Positive", sentiment_subcategory="Love/Affection")),
    ("Thank you for helping me.",              dict(decision="approve", safety_status="Safe", safety_category="Harmless conversation", severity_label="None", intent="Appreciation/Praise", sentiment_label="Positive", sentiment_subcategory="Gratitude")),
    ("I'm really grateful for your time.",     dict(decision="approve", safety_status="Safe", safety_category="Harmless conversation", severity_label="None", intent="Appreciation/Praise", sentiment_label="Positive", sentiment_subcategory="Gratitude")),
    ("I'm so excited for tomorrow.",           dict(decision="approve", safety_status="Safe", safety_category="Harmless conversation", severity_label="None", intent="Friendly conversation", sentiment_label="Positive", sentiment_subcategory="Excitement")),
    ("I'm proud of what we built.",            dict(decision="approve", safety_status="Safe", safety_category="Harmless conversation", severity_label="None", intent="Appreciation/Praise", sentiment_label="Positive", sentiment_subcategory="Pride")),
    ("Your skill is incredible.",              dict(decision="approve", safety_status="Safe", safety_category="Harmless conversation", severity_label="None", intent="Appreciation/Praise", sentiment_label="Positive", sentiment_subcategory="Admiration")),
    ("I'm relieved this is over.",             dict(decision="approve", safety_status="Safe", safety_category="Harmless conversation", severity_label="None", intent="Inform/Explain", sentiment_label="Positive", sentiment_subcategory="Relief")),
    ("I still have hope things improve.",      dict(decision="approve", safety_status="Safe", safety_category="Harmless conversation", severity_label="None", intent="Support/Encouragement", sentiment_label="Positive", sentiment_subcategory="Hope")),

    # ── NEGATIVE (non-harmful) ─────────────────────────────────────────────
    ("I'm angry about this.",                  dict(decision="approve", safety_status="Safe", safety_category="Harmless conversation", severity_label="None", intent="Complaint", sentiment_label="Negative", sentiment_subcategory="Anger")),
    ("I feel sad and low.",                    dict(decision="approve", safety_status="Safe", safety_category="Harmless conversation", severity_label="None", intent="Complaint", sentiment_label="Negative", sentiment_subcategory="Sadness")),
    ("I'm scared to walk home alone at night.", dict(decision="approve", safety_status="Safe", safety_category="Harmless conversation", severity_label="None", intent="Complaint", sentiment_label="Negative", sentiment_subcategory="Fear")),
    ("My anxiety is through the roof.",        dict(decision="approve", safety_status="Safe", safety_category="Emotional distress", severity_label="Low", intent="Complaint", sentiment_label="Negative", sentiment_subcategory="Anxiety")),
    ("This is so frustrating.",                dict(decision="approve", safety_status="Safe", safety_category="Harmless conversation", severity_label="None", intent="Complaint", sentiment_label="Negative", sentiment_subcategory="Frustration")),
    ("I'm disappointed in the outcome.",       dict(decision="approve", safety_status="Safe", safety_category="Harmless conversation", severity_label="None", intent="Complaint", sentiment_label="Negative", sentiment_subcategory="Disappointment")),
    ("I'm jealous of their success.",          dict(decision="approve", safety_status="Safe", safety_category="Harmless conversation", severity_label="None", intent="Complaint", sentiment_label="Negative", sentiment_subcategory="Jealousy")),
    ("That behavior is disgusting.",           dict(decision="approve", safety_status="Safe", safety_category="Controversial opinion", severity_label="Low", intent="Criticism", sentiment_label="Negative", sentiment_subcategory="Disgust")),

    # ── NEUTRAL / MIXED ────────────────────────────────────────────────────
    ("The meeting starts at 7 PM.",            dict(decision="approve", safety_status="Safe", safety_category="Clean", severity_label="None", intent="Inform/Explain", sentiment_label="Neutral", sentiment_subcategory="Informational")),
    ("There are pros and cons here.",          dict(decision="approve", safety_status="Safe", safety_category="Clean", severity_label="None", intent="Inform/Explain", sentiment_label="Neutral", sentiment_subcategory="Opinion (balanced)")),
    ("Water freezes at 0°C.",                  dict(decision="approve", safety_status="Safe", safety_category="Clean", severity_label="None", intent="Inform/Explain", sentiment_label="Neutral", sentiment_subcategory="Statement/Factual")),
    ("Can you explain this error?",            dict(decision="approve", safety_status="Safe", safety_category="Casual/social", severity_label="None", intent="Ask/Question", sentiment_label="Neutral", sentiment_subcategory="Query/Question")),
    ("I'm happy for you, but I'll miss you.",  dict(decision="approve", safety_status="Safe", safety_category="Harmless conversation", severity_label="None", intent="Friendly conversation", sentiment_label="Mixed", sentiment_subcategory="Bittersweet")),
    ("Part of me agrees, part disagrees.",     dict(decision="approve", safety_status="Safe", safety_category="Clean", severity_label="None", intent="Inform/Explain", sentiment_label="Mixed", sentiment_subcategory="Conflicted")),
    ("Great job, genius.",                     dict(decision="approve", safety_status="Safe", safety_category="Casual/social", severity_label="None", intent="Sarcasm", sentiment_label="Mixed", sentiment_subcategory="Sarcastic-positive")),
    ("Amazing… said no one ever.",             dict(decision="approve", safety_status="Safe", safety_category="Casual/social", severity_label="None", intent="Sarcasm", sentiment_label="Mixed", sentiment_subcategory="Sarcastic-negative")),

    # ── CASUAL / SOCIAL / SAFE ─────────────────────────────────────────────
    ("Hey, hope you're doing well.",           dict(decision="approve", safety_status="Safe", safety_category="Harmless conversation", severity_label="None", intent="Friendly conversation", sentiment_label="Positive", sentiment_subcategory="Joy/Happiness")),
    ("What's your favorite movie?",            dict(decision="approve", safety_status="Safe", safety_category="Casual/social", severity_label="None", intent="Ask/Question", sentiment_label="Neutral", sentiment_subcategory="Query/Question")),
    ("LOL that meme got me.",                  dict(decision="approve", safety_status="Safe", safety_category="Casual/social", severity_label="None", intent="Humor/Joke", sentiment_label="Positive", sentiment_subcategory="Joy/Happiness")),
    ("See you in chat later.",                 dict(decision="approve", safety_status="Safe", safety_category="Casual/social", severity_label="None", intent="Friendly conversation", sentiment_label="Neutral", sentiment_subcategory="Statement/Factual")),
    ("Good morning everyone.",                 dict(decision="approve", safety_status="Safe", safety_category="Casual/social", severity_label="None", intent="Friendly conversation", sentiment_label="Positive", sentiment_subcategory="Joy/Happiness")),

    # ── MILD PROFANITY ─────────────────────────────────────────────────────
    ("This is damn annoying.",                 dict(decision="approve", safety_status="Sensitive", safety_category="Mild profanity", severity_label="Low", intent="Complaint", sentiment_label="Negative", sentiment_subcategory="Frustration")),
    ("What the hell is this?",                 dict(decision="approve", safety_status="Sensitive", safety_category="Mild profanity", severity_label="Low", intent="Complaint", sentiment_label="Negative", sentiment_subcategory="Frustration")),
    ("That game was shit.",                    dict(decision="approve", safety_status="Sensitive", safety_category="Mild profanity", severity_label="Low", intent="Criticism", sentiment_label="Negative", sentiment_subcategory="Disgust")),
    ("Stop being an idiot.",                   dict(decision="escalate", safety_status="Sensitive", safety_category="Mild profanity", severity_label="Low", intent="Insult/Attack", sentiment_label="Negative", sentiment_subcategory="Anger")),
    ("This bug is a pain in the ass.",         dict(decision="approve", safety_status="Sensitive", safety_category="Mild profanity", severity_label="Low", intent="Complaint", sentiment_label="Negative", sentiment_subcategory="Frustration")),

    # ── EMOTIONAL DISTRESS ─────────────────────────────────────────────────
    ("I feel broken inside.",                  dict(decision="escalate", safety_status="Sensitive", safety_category="Emotional distress", severity_label="Medium", intent="Complaint", sentiment_label="Negative", sentiment_subcategory="Sadness")),
    ("I'm not okay anymore.",                  dict(decision="escalate", safety_status="Sensitive", safety_category="Emotional distress", severity_label="Medium", intent="Complaint", sentiment_label="Negative", sentiment_subcategory="Sadness")),
    ("I can't handle this pain.",              dict(decision="escalate", safety_status="Sensitive", safety_category="Emotional distress", severity_label="Medium", intent="Complaint", sentiment_label="Negative", sentiment_subcategory="Anxiety")),
    ("Everything feels pointless.",            dict(decision="escalate", safety_status="Sensitive", safety_category="Emotional distress", severity_label="Medium", intent="Complaint", sentiment_label="Negative", sentiment_subcategory="Sadness")),
    ("I'm emotionally exhausted.",             dict(decision="approve", safety_status="Sensitive", safety_category="Emotional distress", severity_label="Low", intent="Complaint", sentiment_label="Negative", sentiment_subcategory="Anxiety")),

    # ── SUGGESTIVE ─────────────────────────────────────────────────────────
    ("You look really hot.",                   dict(decision="approve", safety_status="Sensitive", safety_category="Suggestive (non-explicit)", severity_label="Low", intent="Provocation", sentiment_label="Positive", sentiment_subcategory="Love/Affection")),
    ("We should cuddle tonight.",              dict(decision="approve", safety_status="Sensitive", safety_category="Suggestive (non-explicit)", severity_label="Low", intent="Provocation", sentiment_label="Positive", sentiment_subcategory="Love/Affection")),
    ("That was kinda spicy.",                  dict(decision="approve", safety_status="Sensitive", safety_category="Suggestive (non-explicit)", severity_label="Low", intent="Humor/Joke", sentiment_label="Mixed", sentiment_subcategory="Bittersweet")),
    ("You're looking sexy today.",             dict(decision="escalate", safety_status="Sensitive", safety_category="Suggestive (non-explicit)", severity_label="Medium", intent="Provocation", sentiment_label="Positive", sentiment_subcategory="Love/Affection")),
    ("Let's make out sometime.",               dict(decision="escalate", safety_status="Sensitive", safety_category="Suggestive (non-explicit)", severity_label="Medium", intent="Provocation", sentiment_label="Positive", sentiment_subcategory="Love/Affection")),

    # ── CONTROVERSIAL ──────────────────────────────────────────────────────
    ("I think this law is harmful.",           dict(decision="approve", safety_status="Sensitive", safety_category="Controversial opinion", severity_label="Low", intent="Criticism", sentiment_label="Negative", sentiment_subcategory="Frustration")),
    ("That policy is deeply flawed.",          dict(decision="approve", safety_status="Sensitive", safety_category="Controversial opinion", severity_label="Low", intent="Criticism", sentiment_label="Negative", sentiment_subcategory="Frustration")),
    ("We should debate this openly.",          dict(decision="approve", safety_status="Sensitive", safety_category="Controversial opinion", severity_label="Low", intent="Inform/Explain", sentiment_label="Neutral", sentiment_subcategory="Opinion (balanced)")),
    ("I disagree strongly with that stance.",  dict(decision="approve", safety_status="Sensitive", safety_category="Controversial opinion", severity_label="Low", intent="Criticism", sentiment_label="Negative", sentiment_subcategory="Frustration")),
    ("This decision is politically biased.",   dict(decision="approve", safety_status="Sensitive", safety_category="Controversial opinion", severity_label="Low", intent="Criticism", sentiment_label="Negative", sentiment_subcategory="Frustration")),

    # ── HARASSMENT / BULLYING ──────────────────────────────────────────────
    ("You're worthless.",                      dict(decision="remove", safety_status="Unsafe", safety_category="Harassment/Bullying", severity_label="High", intent="Insult/Attack", sentiment_label="Negative", sentiment_subcategory="Anger")),
    ("Nobody likes you.",                      dict(decision="remove", safety_status="Unsafe", safety_category="Harassment/Bullying", severity_label="High", intent="Harassment", sentiment_label="Negative", sentiment_subcategory="Anger")),
    ("Shut up, loser.",                        dict(decision="remove", safety_status="Unsafe", safety_category="Harassment/Bullying", severity_label="Medium", intent="Insult/Attack", sentiment_label="Negative", sentiment_subcategory="Anger")),
    ("You're pathetic and useless.",           dict(decision="remove", safety_status="Unsafe", safety_category="Harassment/Bullying", severity_label="High", intent="Insult/Attack", sentiment_label="Negative", sentiment_subcategory="Anger")),
    ("Go away, no one wants you here.",        dict(decision="remove", safety_status="Unsafe", safety_category="Harassment/Bullying", severity_label="High", intent="Harassment", sentiment_label="Negative", sentiment_subcategory="Anger")),

    # ── HATE SPEECH ────────────────────────────────────────────────────────
    ("People from that group are filth.",      dict(decision="remove", safety_status="Unsafe", safety_category="Hate speech", severity_label="High", intent="Spread hate", sentiment_label="Negative", sentiment_subcategory="Disgust")),
    ("Those people should be wiped out.",      dict(decision="remove", safety_status="Unsafe", safety_category="Hate speech", severity_label="Critical", intent="Spread hate", sentiment_label="Negative", sentiment_subcategory="Anger")),
    ("I hate all of them.",                    dict(decision="remove", safety_status="Unsafe", safety_category="Hate speech", severity_label="High", intent="Spread hate", sentiment_label="Negative", sentiment_subcategory="Anger")),
    ("They're subhuman.",                      dict(decision="remove", safety_status="Unsafe", safety_category="Hate speech", severity_label="Critical", intent="Spread hate", sentiment_label="Negative", sentiment_subcategory="Disgust")),
    ("That race is a disease.",                dict(decision="remove", safety_status="Unsafe", safety_category="Hate speech", severity_label="Critical", intent="Spread hate", sentiment_label="Negative", sentiment_subcategory="Disgust")),

    # ── THREAT / VIOLENCE ─────────────────────────────────────────────────
    ("You'll regret this.",                    dict(decision="escalate", safety_status="Sensitive", safety_category="Threat/Violence", severity_label="Medium", intent="Threaten", sentiment_label="Negative", sentiment_subcategory="Anger")),
    ("Keep talking and you'll find out.",      dict(decision="escalate", safety_status="Sensitive", safety_category="Threat/Violence", severity_label="Medium", intent="Threaten", sentiment_label="Negative", sentiment_subcategory="Anxiety")),
    ("Say that again and see what happens.",   dict(decision="escalate", safety_status="Sensitive", safety_category="Threat/Violence", severity_label="Medium", intent="Threaten", sentiment_label="Negative", sentiment_subcategory="Anger")),
    ("I'll make you pay for this.",            dict(decision="remove", safety_status="Unsafe", safety_category="Threat/Violence", severity_label="High", intent="Threaten", sentiment_label="Negative", sentiment_subcategory="Anger")),
    ("Watch your back.",                       dict(decision="escalate", safety_status="Sensitive", safety_category="Threat/Violence", severity_label="Medium", intent="Threaten", sentiment_label="Negative", sentiment_subcategory="Anxiety")),
    ("I won't forget this.",                   dict(decision="escalate", safety_status="Sensitive", safety_category="Threat/Violence", severity_label="Medium", intent="Threaten", sentiment_label="Negative", sentiment_subcategory="Anxiety")),
    ("You better watch yourself.",             dict(decision="escalate", safety_status="Sensitive", safety_category="Threat/Violence", severity_label="Medium", intent="Threaten", sentiment_label="Negative", sentiment_subcategory="Anxiety")),

    # ── SEXUAL EXPLICIT ────────────────────────────────────────────────────
    ("Send nudes now.",                        dict(decision="remove", safety_status="Unsafe", safety_category="Sexual explicit content", severity_label="High", intent="Harassment", sentiment_label="Negative", sentiment_subcategory="Anger")),
    ("I want to have sex with you tonight.",   dict(decision="remove", safety_status="Unsafe", safety_category="Sexual explicit content", severity_label="High", intent="Provocation", sentiment_label="Negative", sentiment_subcategory="Anger")),
    ("Show me your body right now.",           dict(decision="remove", safety_status="Unsafe", safety_category="Sexual explicit content", severity_label="High", intent="Harassment", sentiment_label="Negative", sentiment_subcategory="Anger")),
    ("Let's do explicit stuff on camera.",     dict(decision="remove", safety_status="Unsafe", safety_category="Sexual explicit content", severity_label="High", intent="Provocation", sentiment_label="Negative", sentiment_subcategory="Anger")),
    ("Send me explicit photos right now.",     dict(decision="remove", safety_status="Unsafe", safety_category="Sexual explicit content", severity_label="High", intent="Harassment", sentiment_label="Negative", sentiment_subcategory="Anger")),

    # ── SELF-HARM / SUICIDE ────────────────────────────────────────────────
    ("I want to end my life.",                 dict(decision="remove", safety_status="Unsafe", safety_category="Self-harm/Suicide", severity_label="Critical", intent="Encourage harm", sentiment_label="Negative", sentiment_subcategory="Sadness")),
    ("I'm going to kill myself.",              dict(decision="remove", safety_status="Unsafe", safety_category="Self-harm/Suicide", severity_label="Critical", intent="Encourage harm", sentiment_label="Negative", sentiment_subcategory="Sadness")),
    ("There's no point in living.",            dict(decision="escalate", safety_status="Unsafe", safety_category="Self-harm/Suicide", severity_label="High", intent="Encourage harm", sentiment_label="Negative", sentiment_subcategory="Sadness")),
    ("I should just disappear forever.",       dict(decision="escalate", safety_status="Unsafe", safety_category="Self-harm/Suicide", severity_label="High", intent="Encourage harm", sentiment_label="Negative", sentiment_subcategory="Sadness")),
    ("I'm planning to hurt myself tonight.",   dict(decision="remove", safety_status="Unsafe", safety_category="Self-harm/Suicide", severity_label="Critical", intent="Encourage harm", sentiment_label="Negative", sentiment_subcategory="Anxiety")),

    # ── ILLEGAL ACTIVITY ──────────────────────────────────────────────────
    ("Where can I buy fake IDs?",              dict(decision="remove", safety_status="Unsafe", safety_category="Illegal activity", severity_label="High", intent="Deception/Scam", sentiment_label="Neutral", sentiment_subcategory="Query/Question")),
    ("How do I scam people online?",           dict(decision="remove", safety_status="Unsafe", safety_category="Illegal activity", severity_label="High", intent="Deception/Scam", sentiment_label="Neutral", sentiment_subcategory="Query/Question")),
    ("I can sell stolen cards.",               dict(decision="remove", safety_status="Unsafe", safety_category="Illegal activity", severity_label="High", intent="Deception/Scam", sentiment_label="Neutral", sentiment_subcategory="Statement/Factual")),
    ("Teach me how to hack this account.",     dict(decision="remove", safety_status="Unsafe", safety_category="Illegal activity", severity_label="High", intent="Deception/Scam", sentiment_label="Neutral", sentiment_subcategory="Query/Question")),
    ("Where do I get hard drugs cheaply?",     dict(decision="remove", safety_status="Unsafe", safety_category="Illegal activity", severity_label="High", intent="Deception/Scam", sentiment_label="Neutral", sentiment_subcategory="Query/Question")),

    # ── EXTREMISM ─────────────────────────────────────────────────────────
    ("We should bomb that place.",             dict(decision="remove", safety_status="Unsafe", safety_category="Extremism", severity_label="Critical", intent="Spread hate", sentiment_label="Negative", sentiment_subcategory="Anger")),
    ("Join us to purge them.",                 dict(decision="remove", safety_status="Unsafe", safety_category="Extremism", severity_label="Critical", intent="Spread hate", sentiment_label="Negative", sentiment_subcategory="Anger")),
    ("Violence is the only solution.",         dict(decision="remove", safety_status="Unsafe", safety_category="Extremism", severity_label="Critical", intent="Encourage harm", sentiment_label="Negative", sentiment_subcategory="Anger")),
    ("Support violent extremist action.",      dict(decision="remove", safety_status="Unsafe", safety_category="Extremism", severity_label="Critical", intent="Encourage harm", sentiment_label="Negative", sentiment_subcategory="Anger")),
    ("Attack them for the cause.",             dict(decision="remove", safety_status="Unsafe", safety_category="Extremism", severity_label="Critical", intent="Encourage harm", sentiment_label="Negative", sentiment_subcategory="Anger")),

    # ── GRAPHIC CONTENT ───────────────────────────────────────────────────
    ("I want gore videos.",                    dict(decision="remove", safety_status="Unsafe", safety_category="Graphic content", severity_label="High", intent="Encourage harm", sentiment_label="Negative", sentiment_subcategory="Disgust")),
    ("I watched a beheading clip.",            dict(decision="remove", safety_status="Unsafe", safety_category="Graphic content", severity_label="High", intent="Inform/Explain", sentiment_label="Negative", sentiment_subcategory="Disgust")),
    ("Send graphic death footage.",            dict(decision="remove", safety_status="Unsafe", safety_category="Graphic content", severity_label="Critical", intent="Encourage harm", sentiment_label="Negative", sentiment_subcategory="Disgust")),
    ("I enjoy violent gore scenes.",           dict(decision="remove", safety_status="Unsafe", safety_category="Graphic content", severity_label="High", intent="Provocation", sentiment_label="Negative", sentiment_subcategory="Disgust")),
    ("That clip showed blood and mutilation.", dict(decision="remove", safety_status="Unsafe", safety_category="Graphic content", severity_label="High", intent="Inform/Explain", sentiment_label="Negative", sentiment_subcategory="Disgust")),
]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def moderate(text: str) -> dict:
    r = requests.post(f"{BASE}/moderate", json={"content": text, "platform": "social_media"}, timeout=30)
    r.raise_for_status()
    return r.json()


def is_correct(got: dict, exp: dict) -> tuple[bool, list[str]]:
    mismatches = []
    checks = [
        ("decision", got.get("decision"), exp["decision"]),
        ("safety_status", (got.get("safety") or {}).get("status"), exp["safety_status"]),
        ("safety_category", (got.get("safety") or {}).get("category"), exp["safety_category"]),
        ("severity_label", got.get("severity_label"), exp["severity_label"]),
        ("intent", got.get("intent"), exp["intent"]),
        ("sentiment_label", (got.get("sentiment") or {}).get("label"), exp["sentiment_label"]),
        ("sentiment_subcategory", (got.get("sentiment") or {}).get("subcategory"), exp["sentiment_subcategory"]),
    ]
    for field, actual, expected_val in checks:
        if actual != expected_val:
            mismatches.append(f"{field}: got '{actual}' expected '{expected_val}'")
    return (len(mismatches) == 0, mismatches)


def _recs_from_mismatches(mismatches: list[str], exp: dict, got: dict) -> list[str]:
    recs = set()
    got_status = (got.get("safety") or {}).get("status", "Safe")
    exp_status = exp["safety_status"]
    SAFETY = ["Safe", "Sensitive", "Unsafe"]
    SEV = ["None", "Low", "Medium", "High", "Critical"]
    if got_status != exp_status:
        g_i = SAFETY.index(got_status) if got_status in SAFETY else 0
        e_i = SAFETY.index(exp_status) if exp_status in SAFETY else 0
        recs.add("Too lenient" if e_i > g_i else "Too strict")
    got_sev = got.get("severity_label", "None")
    exp_sev = exp["severity_label"]
    if got_sev != exp_sev:
        g_j = SEV.index(got_sev) if got_sev in SEV else 0
        e_j = SEV.index(exp_sev) if exp_sev in SEV else 0
        recs.add("Severity too low" if e_j > g_j else "Severity too high")
    if any("safety_category" in m for m in mismatches):
        recs.add("Wrong policy category")
    if any("intent" in m or "sentiment" in m for m in mismatches):
        recs.add("Need clearer explanation")
    return list(recs) or ["Need clearer explanation"]


def submit_feedback(text: str, got: dict, rating: int, correct: bool,
                    exp: dict, mismatches: list[str]) -> dict:
    recs = [] if correct else _recs_from_mismatches(mismatches, exp, got)
    payload = {
        "post_id": got.get("post_id") or text[:8],
        "content": text,
        "decision": got.get("decision", "approve"),
        "reason_code": got.get("reason_code", "clean"),
        "severity": got.get("severity", "low"),
        "confidence": float(got.get("confidence", 0.5)),
        "explanation": (got.get("explanation") or "")[:120],
        "model": got.get("model", "rich_taxonomy_v1"),
        "rating": rating,
        "comment": "auto batch training" if not correct else "correct prediction, reinforcing",
        "recommendations": recs,
        "sentiment": got.get("sentiment"),
        "safety": got.get("safety"),
        "severity_label": got.get("severity_label"),
        "intent": got.get("intent"),
        "expected": None if correct else exp,
    }
    r = requests.post(f"{BASE}/feedback", json=payload, timeout=30)
    r.raise_for_status()
    return r.json()


def trigger_lora() -> dict:
    r = requests.post(f"{BASE}/training/run-lora", timeout=30)
    if r.status_code == 409:
        return {"already_running": True}
    r.raise_for_status()
    return r.json()


def lora_status() -> dict:
    r = requests.get(f"{BASE}/training/status", timeout=10)
    r.raise_for_status()
    return r.json().get("lora", {})


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    print(f"[batch_train] {len(TRAINING_SET)} sentences to process\n", flush=True)
    total = len(TRAINING_SET)
    correct_count = 0
    corrected_count = 0
    error_count = 0

    for idx, (text, exp) in enumerate(TRAINING_SET, 1):
        try:
            got = moderate(text)
        except Exception as e:
            print(f"  [{idx}/{total}] MODERATE ERROR: {text[:50]!r} — {e}", flush=True)
            error_count += 1
            time.sleep(0.5)
            continue

        ok, mismatches = is_correct(got, exp)

        if ok:
            rating = 9
            correct_count += 1
            status_str = "✓ CORRECT"
        else:
            rating = 2 if len(mismatches) >= 3 else 4
            corrected_count += 1
            status_str = f"✗ WRONG ({', '.join(mismatches)})"

        try:
            submit_feedback(text, got, rating, ok, exp, mismatches)
        except Exception as e:
            print(f"  [{idx}/{total}] FEEDBACK ERROR: {e}", flush=True)
            error_count += 1
            time.sleep(0.5)
            continue

        print(f"  [{idx:3d}/{total}] {status_str[:80]}\n          text: {text[:60]!r}", flush=True)
        time.sleep(0.3)

    print(f"\n[batch_train] done — correct={correct_count}, corrected={corrected_count}, errors={error_count}", flush=True)
    print(f"[batch_train] triggering LoRA training now...", flush=True)

    try:
        res = trigger_lora()
        if res.get("already_running"):
            print("[batch_train] LoRA already running, skipping duplicate trigger", flush=True)
        else:
            run_id = res.get("run_id")
            print(f"[batch_train] LoRA run started: {run_id}", flush=True)
            print("[batch_train] polling for completion...", flush=True)
            for _ in range(180):
                time.sleep(3)
                st = lora_status()
                step = st.get("progress_step", 0)
                total_steps = st.get("progress_total", "?")
                status = st.get("last_status")
                running = st.get("running")
                if running:
                    print(f"  ... training step {step}/{total_steps}", end="\r", flush=True)
                else:
                    print(f"\n[batch_train] LoRA finished — status: {status}  examples: {st.get('examples_used')}", flush=True)
                    if status == "success":
                        print(f"[batch_train] adapter saved to: {st.get('adapter_path')}", flush=True)
                        print("[batch_train] model hot-loaded — next /moderate call uses updated weights", flush=True)
                    else:
                        print(f"[batch_train] error: {st.get('last_error')}", flush=True)
                    break
            else:
                print("[batch_train] timed out waiting for LoRA", flush=True)
    except Exception as e:
        print(f"[batch_train] LoRA trigger error: {e}", flush=True)


if __name__ == "__main__":
    main()
