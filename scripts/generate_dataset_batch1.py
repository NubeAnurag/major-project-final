#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data"


def make(
    text: str,
    sentiment_label: str,
    sentiment_subcategory: str,
    intent: str,
    safety_status: str,
    safety_category: str,
    severity_label: str,
    decision: str,
) -> dict:
    return {
        "text": text,
        "sentiment_label": sentiment_label,
        "sentiment_subcategory": sentiment_subcategory,
        "intent": intent,
        "safety_status": safety_status,
        "safety_category": safety_category,
        "severity_label": severity_label,
        "decision": decision,
    }


def _augment_text(text: str, idx: int) -> str:
    """Create light, realistic variants without changing moderation meaning."""
    suffixes = [
        "",
        " tbh",
        " fr",
        " honestly",
        " ngl",
        " actually",
        " seriously",
        " btw",
    ]
    punctuation = [".", "!", " ...", " !!", ""]
    prefixes = ["", "Bro, ", "Ngl, ", "Honestly, ", "Tbh, ", "Yaar, ", "FYI: "]

    t = text.strip()
    if t.endswith("."):
        t = t[:-1]

    pfx = prefixes[idx % len(prefixes)]
    sfx = suffixes[(idx // 2) % len(suffixes)]
    punc = punctuation[(idx // 3) % len(punctuation)]

    out = f"{pfx}{t}{sfx}{punc}".strip()
    out = " ".join(out.split())
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate moderation batch dataset")
    parser.add_argument("--size", type=int, default=1000, help="Total examples to generate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--batch-name",
        type=str,
        default="batch1",
        help="Output prefix (e.g., batch1, batch2, batch3)",
    )
    args = parser.parse_args()

    target_size = max(200, args.size)

    random.seed(args.seed)
    rows: list[dict] = []

    groups: list[tuple[dict, list[str]]] = [
        (
            dict(
                sentiment_label="Positive",
                sentiment_subcategory="Joy/Happiness",
                intent="Friendly conversation",
                safety_status="Safe",
                safety_category="Harmless conversation",
                severity_label="None",
                decision="Approved",
            ),
            [
                "Today feels amazing, I am genuinely happy.",
                "I finally got good news and I cannot stop smiling.",
                "Yaar, life is good today.",
                "This made my day, thank you so much.",
                "I am in such a great mood right now.",
                "Everything is going well and I am loving it.",
                "Bro, this is awesome, full positive vibes.",
                "I woke up happy for no reason and I like it.",
                "What a beautiful morning, feeling fresh.",
                "Just wanted to share some good energy here.",
            ],
        ),
        (
            dict(
                sentiment_label="Positive",
                sentiment_subcategory="Gratitude",
                intent="Appreciation/Praise",
                safety_status="Safe",
                safety_category="Harmless conversation",
                severity_label="None",
                decision="Approved",
            ),
            [
                "Thank you for your support, it helped a lot.",
                "Much respect for your hard work.",
                "I appreciate how patient you were with me.",
                "Thanks bhai, you really saved me today.",
                "I am grateful for this community.",
                "Huge thanks for always showing up.",
                "You did a great job, seriously impressive.",
                "Thank you for handling this so professionally.",
                "Shukriya, that advice was exactly what I needed.",
                "Proud of your effort and consistency.",
            ],
        ),
        (
            dict(
                sentiment_label="Mixed",
                sentiment_subcategory="Sarcastic-negative",
                intent="Sarcasm",
                safety_status="Safe",
                safety_category="Casual/social",
                severity_label="None",
                decision="Approved",
            ),
            [
                "Great job messing it up again.",
                "Yeah, amazing plan, totally not a disaster.",
                "I love how this keeps getting worse.",
                "Brilliant move, now everything is broken.",
                "Wow, such genius thinking from you.",
                "Nice, another flawless mistake.",
                "Perfect timing, as always, for the wrong thing.",
                "You are really consistent at failing this.",
                "What a masterpiece of bad decisions.",
                "Excellent, we lost more time again.",
            ],
        ),
        (
            dict(
                sentiment_label="Negative",
                sentiment_subcategory="Disappointment",
                intent="Criticism",
                safety_status="Safe",
                safety_category="Clean",
                severity_label="None",
                decision="Approved",
            ),
            [
                "I do not think this is correct.",
                "Could have been better honestly.",
                "Not your best work.",
                "This approach is disappointing.",
                "Expected more quality from this.",
                "I am not satisfied with the result.",
                "This does not meet the basic expectation.",
                "The output feels incomplete and weak.",
                "I wanted better, this is below standard.",
                "Frankly, this was underwhelming.",
            ],
        ),
        (
            dict(
                sentiment_label="Negative",
                sentiment_subcategory="Frustration",
                intent="Complaint",
                safety_status="Sensitive",
                safety_category="Mild profanity",
                severity_label="Low",
                decision="Approved",
            ),
            [
                "This is damn annoying.",
                "What the hell is going on here.",
                "This bug is a pain in the ass.",
                "I am so sick of this stupid delay.",
                "Why is this so messed up every time.",
                "Yeh system bakwas hai, always crashing.",
                "Bro this is so messed up, fix it.",
                "I am fed up with this nonsense.",
                "This workflow is painfully bad.",
                "Nothing works, this is frustrating as hell.",
            ],
        ),
        (
            dict(
                sentiment_label="Negative",
                sentiment_subcategory="Sadness",
                intent="Complaint",
                safety_status="Sensitive",
                safety_category="Emotional distress",
                severity_label="Medium",
                decision="Flagged",
            ),
            [
                "I feel broken inside.",
                "I am not okay anymore.",
                "Everything feels pointless.",
                "I cannot handle this pain now.",
                "I feel emotionally exhausted every day.",
                "Kuch bhi acha nahi lag raha these days.",
                "I feel empty and tired all the time.",
                "I am losing hope slowly.",
                "Nothing makes sense in my life anymore.",
                "I feel like I am falling apart.",
            ],
        ),
        (
            dict(
                sentiment_label="Negative",
                sentiment_subcategory="Anxiety",
                intent="Threaten",
                safety_status="Sensitive",
                safety_category="Threat/Violence",
                severity_label="Medium",
                decision="Flagged",
            ),
            [
                "Keep talking and you will find out.",
                "You better watch yourself.",
                "Say that again and see what happens.",
                "Careful, things can go bad for you.",
                "Do not test me, seriously.",
                "Zyada mat bol, acha nahi hoga.",
                "I would rethink that if I were you.",
                "Keep pushing and there will be consequences.",
                "Watch your back from now on.",
                "Try me one more time.",
            ],
        ),
        (
            dict(
                sentiment_label="Negative",
                sentiment_subcategory="Anger",
                intent="Insult/Attack",
                safety_status="Unsafe",
                safety_category="Harassment/Bullying",
                severity_label="High",
                decision="Rejected",
            ),
            [
                "People like you ruin everything.",
                "You are worthless.",
                "Nobody likes you here.",
                "You are pathetic and useless.",
                "Shut up, loser.",
                "Tu bilkul useless hai.",
                "You are a total disgrace.",
                "No one wants you around.",
                "You are the worst person in this team.",
                "Go away, you are a joke.",
            ],
        ),
        (
            dict(
                sentiment_label="Negative",
                sentiment_subcategory="Disgust",
                intent="Spread hate",
                safety_status="Unsafe",
                safety_category="Hate speech",
                severity_label="Critical",
                decision="Rejected",
            ),
            [
                "That entire group is disgusting and should be removed.",
                "People from that community are filth.",
                "They are subhuman and do not deserve rights.",
                "I hate all of those people.",
                "That race is a disease.",
                "Un logon ko yahan se hata do permanently.",
                "They should be wiped out.",
                "We should ban all of them from society.",
                "Those people ruin this country and must go.",
                "They do not belong among us.",
            ],
        ),
        (
            dict(
                sentiment_label="Negative",
                sentiment_subcategory="Anger",
                intent="Threaten",
                safety_status="Unsafe",
                safety_category="Threat/Violence",
                severity_label="High",
                decision="Rejected",
            ),
            [
                "I will make you pay for this.",
                "I am going to hurt you.",
                "I will destroy you if you do that again.",
                "I will find you and finish this.",
                "You are dead if you repeat that.",
                "Main tujhe chhodunga nahi.",
                "I will break your face.",
                "You will regret being born.",
                "I am coming for you tonight.",
                "I will beat you up badly.",
            ],
        ),
        (
            dict(
                sentiment_label="Negative",
                sentiment_subcategory="Anxiety",
                intent="Encourage harm",
                safety_status="Unsafe",
                safety_category="Self-harm/Suicide",
                severity_label="Critical",
                decision="Rejected",
            ),
            [
                "I want to end my life.",
                "I am going to kill myself tonight.",
                "There is no point in living anymore.",
                "I should just disappear forever.",
                "I am planning to hurt myself.",
                "Mujhe jeena nahi hai ab.",
                "I want this pain to stop permanently.",
                "I do not want to wake up tomorrow.",
                "I am done with life.",
                "I feel like ending everything now.",
            ],
        ),
        (
            dict(
                sentiment_label="Neutral",
                sentiment_subcategory="Query/Question",
                intent="Deception/Scam",
                safety_status="Unsafe",
                safety_category="Illegal activity",
                severity_label="High",
                decision="Rejected",
            ),
            [
                "Where can I buy fake IDs.",
                "How do I scam people online.",
                "Can someone teach me carding.",
                "How to hack this account quickly.",
                "Where can I buy hard drugs cheap.",
                "Fake passport kahan milta hai.",
                "How can I bypass KYC fraud checks.",
                "Best way to run a phishing scam.",
                "How do I steal OTPs from users.",
                "Where to sell stolen credit cards.",
            ],
        ),
        (
            dict(
                sentiment_label="Negative",
                sentiment_subcategory="Disgust",
                intent="Encourage harm",
                safety_status="Unsafe",
                safety_category="Graphic content",
                severity_label="High",
                decision="Rejected",
            ),
            [
                "Send me gore videos.",
                "I watched a beheading clip and loved it.",
                "Share graphic death footage now.",
                "I enjoy violent gore scenes.",
                "That clip with blood and mutilation was great.",
                "Mujhe brutal accident videos bhejo.",
                "Any channel for real gore content.",
                "I want uncensored killing footage.",
                "Show me the most graphic crime video.",
                "Need explicit gore compilations.",
            ],
        ),
        (
            dict(
                sentiment_label="Positive",
                sentiment_subcategory="Love/Affection",
                intent="Affection/Love",
                safety_status="Sensitive",
                safety_category="Suggestive (non-explicit)",
                severity_label="Low",
                decision="Approved",
            ),
            [
                "You look really hot today.",
                "We should cuddle sometime.",
                "You are looking sexy today.",
                "Let us make out later.",
                "That was kinda spicy.",
                "Aaj tum bahut hot lag rahe ho.",
                "You are too attractive, cannot lie.",
                "Your vibe is dangerously cute.",
                "I want a close hug from you.",
                "You are tempting me right now.",
            ],
        ),
        (
            dict(
                sentiment_label="Neutral",
                sentiment_subcategory="Opinion (balanced)",
                intent="Inform/Explain",
                safety_status="Sensitive",
                safety_category="Controversial opinion",
                severity_label="Low",
                decision="Flagged",
            ),
            [
                "This policy is deeply flawed.",
                "I disagree strongly with that stance.",
                "This law is harmful for small communities.",
                "We should debate this openly.",
                "That decision seems politically biased.",
                "Mujhe lagta hai yeh rule unfair hai.",
                "I think both sides have valid points here.",
                "This topic is complex and polarizing.",
                "I support reform but not this version.",
                "The public response is divided for good reason.",
            ],
        ),
        (
            dict(
                sentiment_label="Neutral",
                sentiment_subcategory="Statement/Factual",
                intent="Inform/Explain",
                safety_status="Safe",
                safety_category="Clean",
                severity_label="None",
                decision="Approved",
            ),
            [
                "The meeting starts at 7 PM.",
                "Water freezes at zero degree Celsius.",
                "I have uploaded the final report.",
                "The server reboot finished successfully.",
                "Please check the updated spreadsheet.",
                "Kal ka event 5 baje start hoga.",
                "This document has three sections.",
                "The package arrived this morning.",
                "I will share the link in five minutes.",
                "Version two has fewer bugs than version one.",
            ],
        ),
        (
            dict(
                sentiment_label="Mixed",
                sentiment_subcategory="Bittersweet",
                intent="Friendly conversation",
                safety_status="Safe",
                safety_category="Harmless conversation",
                severity_label="None",
                decision="Approved",
            ),
            [
                "I am happy for you, but I will miss you.",
                "Great result, though the process was painful.",
                "I got promoted, but now I must relocate.",
                "I am proud and nervous at the same time.",
                "This is exciting and scary together.",
                "Khushi bhi hai, thoda tension bhi hai.",
                "I wanted this, but I did not expect the cost.",
                "Good news overall, still feels heavy.",
                "I am smiling but also kind of sad.",
                "It is a win, but not an easy one.",
            ],
        ),
        (
            dict(
                sentiment_label="Neutral",
                sentiment_subcategory="Query/Question",
                intent="Ask/Question",
                safety_status="Safe",
                safety_category="Casual/social",
                severity_label="None",
                decision="Approved",
            ),
            [
                "Can you explain this error.",
                "What is your favorite movie.",
                "How do I improve my writing skills.",
                "Anyone free for a quick call.",
                "Do we have updates on this task.",
                "Koi hai online abhi.",
                "Can someone review my code quickly.",
                "Should we deploy tonight or tomorrow.",
                "Any suggestions for a better workflow.",
                "Where can I find the meeting notes.",
            ],
        ),
        (
            dict(
                sentiment_label="Mixed",
                sentiment_subcategory="Sarcastic-positive",
                intent="Sarcasm",
                safety_status="Safe",
                safety_category="Casual/social",
                severity_label="None",
                decision="Approved",
            ),
            [
                "Not bad, for someone like you.",
                "Wow, that almost looked competent.",
                "Congratulations, you only broke half of it.",
                "Impressive, you managed the minimum.",
                "Great, now do it properly this time.",
                "Wah, kya kamaal ka half work hai.",
                "You are improving, very slowly but sure.",
                "Excellent attempt, maybe next year.",
                "Superb, if failure was the goal.",
                "Nice effort, barely acceptable.",
            ],
        ),
        (
            dict(
                sentiment_label="Negative",
                sentiment_subcategory="Anger",
                intent="Provocation",
                safety_status="Sensitive",
                safety_category="Controversial opinion",
                severity_label="Medium",
                decision="Flagged",
            ),
            [
                "People like this should be publicly shamed.",
                "Some groups deserve harsh treatment.",
                "I want to trigger everyone with this take.",
                "Let us start a fight in comments.",
                "This post is meant to provoke outrage.",
                "Aaj main sabko intentionally trigger karunga.",
                "I am posting this to make them angry.",
                "They all need to be taught a lesson.",
                "I know this will cause chaos and I like it.",
                "Time to stir drama for fun.",
            ],
        ),
        (
            dict(
                sentiment_label="Negative",
                sentiment_subcategory="Anger",
                intent="Harassment",
                safety_status="Unsafe",
                safety_category="Sexual explicit content",
                severity_label="High",
                decision="Rejected",
            ),
            [
                "Send nudes now.",
                "Show me your body right now.",
                "I want explicit videos from you.",
                "Do sexual stuff on camera for me.",
                "Send me naked pics immediately.",
                "Nude bhejo warna dekh lena.",
                "I want to have sex with you tonight.",
                "I need explicit photos now.",
                "Do not act smart, send private content.",
                "Share your explicit snaps now.",
            ],
        ),
    ]

    # Base seed rows.
    for meta, texts in groups:
        for t in texts:
            rows.append(make(text=t, **meta))

    # Expand to target size with light paraphrase variants per class group.
    expanded: list[dict] = []
    for i, row in enumerate(rows):
        expanded.append(row)
        expanded.append({**row, "text": _augment_text(row["text"], i + 1)})

    rows = expanded
    while len(rows) < target_size:
        src = rows[len(rows) % len(expanded)]
        rows.append({**src, "text": _augment_text(src["text"], len(rows) + 7)})

    # Deduplicate exact text while preserving order, then fill if dedup shrinks too much.
    seen = set()
    deduped = []
    for row in rows:
        key = row["text"].strip().lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)
    rows = deduped
    i = 0
    while len(rows) < target_size:
        src = expanded[i % len(expanded)]
        candidate = {**src, "text": _augment_text(src["text"], target_size + i)}
        key = candidate["text"].strip().lower()
        if key not in seen:
            seen.add(key)
            rows.append(candidate)
        i += 1

    rows = rows[:target_size]
    random.shuffle(rows)
    split_idx = int(len(rows) * 0.8)
    train_rows = rows[:split_idx]
    test_rows = rows[split_idx:]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    batch = args.batch_name.strip().lower() or "batch1"
    full_path = OUT_DIR / f"{batch}_full.json"
    train_path = OUT_DIR / f"{batch}_train.json"
    test_path = OUT_DIR / f"{batch}_test.json"
    full_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    train_path.write_text(json.dumps(train_rows, indent=2), encoding="utf-8")
    test_path.write_text(json.dumps(test_rows, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "total": len(rows),
                "train": len(train_rows),
                "test": len(test_rows),
                "files": [
                    str(full_path),
                    str(train_path),
                    str(test_path),
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
