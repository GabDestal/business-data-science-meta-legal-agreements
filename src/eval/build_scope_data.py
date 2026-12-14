"""Build the 5-category scope dataset from the hand-written TSV files.

Inputs (human-readable, reviewed by the team):
    data/eval/scope_examples.tsv   400 distinct questions, 80 per category
    data/eval/scope_challenge.tsv  50 realistic, messier questions written separately

Outputs:
    data/eval/scope_data.jsonl       train / val / test (70 / 15 / 15, stratified)
    data/eval/scope_challenge.jsonl  extra evaluation-only set, never used for training

Guarantees, checked on every run (the script fails loudly otherwise):
    * no exact duplicates (case/whitespace-insensitive) anywhere;
    * no near-duplicates (word Jaccard >= 0.8) between train and val/test/challenge,
      so the held-out score measures generalisation, not memorisation.

Usage:
    python -m src.eval.build_scope_data
"""
from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

from src.classifier.labels import CATEGORIES, label_from_code
from src.collect.sources import REPO_ROOT

EVAL_DIR = REPO_ROOT / "data" / "eval"
EXAMPLES_TSV = EVAL_DIR / "scope_examples.tsv"
CHALLENGE_TSV = EVAL_DIR / "scope_challenge.tsv"
OUT_PATH = EVAL_DIR / "scope_data.jsonl"
CHALLENGE_OUT = EVAL_DIR / "scope_challenge.jsonl"

SPLIT_FRACTIONS = {"train": 0.70, "val": 0.15}  # remainder -> test
NEAR_DUP_JACCARD = 0.8
_WORD = re.compile(r"[a-z0-9']+")


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def tokens(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def read_tsv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return [
            {"text": r["text"].strip(), "label": label_from_code(r["label"])}
            for r in csv.DictReader(f, delimiter="\t")
            if r.get("text", "").strip()
        ]


def check_no_duplicates(rows: list[dict], name: str) -> None:
    counts = Counter(normalize(r["text"]) for r in rows)
    dups = [t for t, n in counts.items() if n > 1]
    if dups:
        raise ValueError(f"{name}: {len(dups)} duplicated texts, e.g. {dups[:3]}")


def near_duplicates(train: list[dict], other: list[dict]) -> list[tuple[str, str, float]]:
    train_toks = [(r["text"], tokens(r["text"])) for r in train]
    hits = []
    for r in other:
        t = tokens(r["text"])
        for text, tt in train_toks:
            score = jaccard(t, tt)
            if score >= NEAR_DUP_JACCARD:
                hits.append((r["text"], text, score))
    return hits


def stratified_split(rows: list[dict], seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    out: list[dict] = []
    for label in CATEGORIES:
        items = [r for r in rows if r["label"] == label]
        rng.shuffle(items)
        n = len(items)
        n_train = round(SPLIT_FRACTIONS["train"] * n)
        n_val = round(SPLIT_FRACTIONS["val"] * n)
        for i, r in enumerate(items):
            split = "train" if i < n_train else "val" if i < n_train + n_val else "test"
            out.append({"id": f"{label[0]}-{i + 1:03d}", "split": split, **r})
    rng.shuffle(out)
    return out


def build(seed: int = 42) -> tuple[list[dict], list[dict]]:
    examples = read_tsv(EXAMPLES_TSV)
    challenge = read_tsv(CHALLENGE_TSV)
    check_no_duplicates(examples + challenge, "examples + challenge")

    rows = stratified_split(examples, seed=seed)
    train = [r for r in rows if r["split"] == "train"]
    held_out = [r for r in rows if r["split"] != "train"]
    leaks = near_duplicates(train, held_out + challenge)
    if leaks:
        msg = "\n".join(f"  {a!r} ~ {b!r} ({s:.2f})" for a, b, s in leaks[:10])
        raise ValueError(f"{len(leaks)} near-duplicates between train and held-out data:\n{msg}")

    challenge_rows = [
        {"id": f"c-{i + 1:03d}", "split": "challenge", **r} for i, r in enumerate(challenge)
    ]
    return rows, challenge_rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    rows, challenge = build()
    write_jsonl(OUT_PATH, rows)
    write_jsonl(CHALLENGE_OUT, challenge)
    print(f"Wrote {len(rows)} examples -> {OUT_PATH}")
    print(f"Wrote {len(challenge)} challenge examples -> {CHALLENGE_OUT}")
    for label in CATEGORIES:
        c = Counter(r["split"] for r in rows if r["label"] == label)
        ch = sum(r["label"] == label for r in challenge)
        print(
            f"  {label:28s} | train={c['train']:2d}  val={c['val']:2d}  "
            f"test={c['test']:2d}  challenge={ch:2d}"
        )


if __name__ == "__main__":
    main()
