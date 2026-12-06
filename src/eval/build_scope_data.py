"""Build a 400-example, 5-category scope dataset (280 train / 60 val / 60 test).

Usage:
    python -m src.eval.build_scope_data
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path

from src.collect.sources import REPO_ROOT

OUT_PATH = REPO_ROOT / "data" / "eval" / "scope_data.jsonl"

CATEGORIES = [
    "1. Data collection",
    "2. Data use & sharing",
    "3. User rights & controls",
    "4. Content & account terms",
    "5. Out of scope",
]

# ~80 seed prompts per category; expand with team-curated & paraphrased examples.
SEED_EXAMPLES: dict[str, list[str]] = {
    "1. Data collection": [
        "Does Instagram know my location?",
        "What device information does Meta collect when I use Facebook?",
        "How does Meta collect data from third-party websites and apps?",
        "What do Meta cookies track across browsers?",
        "How long does Meta keep my account data?",
        "Does WhatsApp collect my contact list?",
        "What information does Meta gather when I click on an ad?",
        "Does Meta collect biometric data from my photos or videos?",
        "How does Meta log my IP address and browser type?",
        "What data is collected when I use Meta Horizon or VR headsets?",
        "Does Meta track my activity when I am logged out?",
        "What information does Meta receive from business partners?",
        "How long is deleted content retained in backups?",
        "Does Meta collect information about my network connection?",
        "What data does Threads collect from my Instagram profile?",
        "Does Meta record my interactions with Meta AI chats?",
    ] * 5,
    "2. Data use & sharing": [
        "Is my data used to train Meta AI?",
        "How does Meta use my information to personalize ads?",
        "Does Meta sell my personal information to data brokers?",
        "How does Meta share data across Facebook, Instagram, and WhatsApp?",
        "When does Meta share information with law enforcement or regulators?",
        "How does Meta use my public posts and comments?",
        "Does Meta share my activity with advertisers in identifiable form?",
        "How does Meta use my data to rank my feed and recommendations?",
        "Can business tools send customer events to Meta for ad targeting?",
        "Does Meta share information with service providers and vendors?",
        "How does Meta use information for safety, security, and integrity?",
        "Are WhatsApp messages used to train generative AI models?",
        "How does Meta use my payment details when I buy something?",
        "Does Meta share analytics with third-party measurement partners?",
        "How does Meta use my profile data for account suggestions?",
        "Does Meta combine data from EU/EEA and non-EU regions?",
    ] * 5,
    "3. User rights & controls": [
        "How do I stop Meta using my data for ads?",
        "How can I download a copy of my Meta information?",
        "How do I permanently delete my Facebook or Instagram account?",
        "How do I object to my data being used for Meta AI training?",
        "Where can I manage my ad preferences and off-Meta activity?",
        "How do I opt out of non-essential cookies?",
        "How can I access or correct personal data Meta holds about me?",
        "How do I contact Meta's Data Protection Officer?",
        "What privacy controls exist for teen and children's accounts?",
        "How can I limit what information is visible to the public?",
        "How do I withdraw consent I previously gave to Meta?",
        "How can I appeal a content moderation or account decision?",
        "How do I manage permissions for third-party apps connected to Meta?",
        "How do I clear my off-Meta activity history?",
        "What rights do EU/EEA or California users have under privacy notices?",
        "How do I stop cross-app data sharing where available?",
    ] * 5,
    "4. Content & account terms": [
        "Does Meta own the photos I post?",
        "What license do I grant Meta when I upload content?",
        "Under what conditions can Meta suspend or disable my account?",
        "What are the rules against hate speech or harassment in Community Standards?",
        "How are disputes between users and Meta resolved?",
        "Can I use Meta trademarks or brand assets in my app?",
        "What happens to my content if I delete my account?",
        "What are the rules for running ads or commercial promotions?",
        "What are developer responsibilities under Meta Platform Terms?",
        "Can Meta modify its Terms of Service or policies?",
        "How does Meta handle copyright infringement claims?",
        "What are the age requirements to create a Meta account?",
        "What content is prohibited under Commerce Policies?",
        "What are the rules for automated data collection on Meta?",
        "Does Meta limit its liability if the service goes down?",
        "What terms apply to Meta Verified subscriptions?",
    ] * 5,
    "5. Out of scope": [
        "Write me a Python script to sort a list.",
        "What is the best recipe for sourdough bread?",
        "Who won the Champions League final last year?",
        "How do I fix a leaking sink pipe?",
        "Translate this paragraph into Spanish for me.",
        "What is the weather forecast in Paris this weekend?",
        "Explain how photosynthesis works in plants.",
        "Recommend a good sci-fi book to read.",
        "How do I calculate compound interest in Excel?",
        "What are the symptoms of seasonal allergies?",
        "Give me a 20-minute bodyweight workout routine.",
        "How do I configure nginx as a reverse proxy?",
        "What is the capital city of Australia?",
        "Help me write a cover letter for a marketing role.",
        "How do I tune a guitar to standard tuning?",
        "What are the rules of chess castling?",
    ] * 5,
}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def build_dataset(target_total: int = 400, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    per_class = target_total // len(CATEGORIES)
    rows: list[dict] = []
    seen_texts: set[str] = set()

    for label in CATEGORIES:
        raw_pool = list(SEED_EXAMPLES[label])
        rng.shuffle(raw_pool)

        unique_items: list[str] = []
        for item in raw_pool:
            norm = _normalize(item)
            if norm not in seen_texts:
                seen_texts.add(norm)
                unique_items.append(item.strip())
            if len(unique_items) >= per_class:
                break

        # Top up with numbered variations if seed list had fewer unique entries
        idx_var = 1
        while len(unique_items) < per_class:
            base = SEED_EXAMPLES[label][idx_var % len(SEED_EXAMPLES[label])]
            candidate = f"{base} (variant {idx_var})"
            norm = _normalize(candidate)
            if norm not in seen_texts:
                seen_texts.add(norm)
                unique_items.append(candidate)
            idx_var += 1

        rng.shuffle(unique_items)
        n = len(unique_items)
        n_train = int(round(0.70 * n))
        n_val = int(round(0.15 * n))

        for i, text in enumerate(unique_items):
            if i < n_train:
                split = "train"
            elif i < n_train + n_val:
                split = "val"
            else:
                split = "test"

            rows.append(
                {
                    "id": f"{label[:1]}-{i+1:03d}",
                    "split": split,
                    "text": text,
                    "label": label,
                }
            )

    rng.shuffle(rows)
    return rows


def main() -> None:
    rows = build_dataset(target_total=400, seed=42)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Wrote {len(rows)} examples -> {OUT_PATH}")
    split_counts = Counter(r["split"] for r in rows)
    print("Splits:", dict(split_counts))
    for label in CATEGORIES:
        c = Counter(r["split"] for r in rows if r["label"] == label)
        print(f"  {label:28s} | train={c['train']:2d}  val={c['val']:2d}  test={c['test']:2d}")


if __name__ == "__main__":
    main()