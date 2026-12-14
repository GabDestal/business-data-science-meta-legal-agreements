"""The committed scope dataset must stay leak-free, balanced and in sync with the TSV sources."""
import json
from collections import Counter

from src.classifier.labels import CATEGORIES
from src.eval import build_scope_data as b


def _load(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def test_build_is_deterministic_and_matches_committed_files():
    rows, challenge = b.build()
    assert rows == _load(b.OUT_PATH), "scope_data.jsonl is stale: run python -m src.eval.build_scope_data"
    assert challenge == _load(b.CHALLENGE_OUT)


def test_meets_brief_minimums_and_is_balanced():
    rows = _load(b.OUT_PATH)
    assert len(rows) >= 300 and len(CATEGORIES) >= 3
    per_split = Counter((r["label"], r["split"]) for r in rows)
    for label in CATEGORIES:
        assert per_split[(label, "test")] == per_split[(CATEGORIES[0], "test")]


def test_no_overlap_between_train_and_held_out():
    rows = _load(b.OUT_PATH)
    train = [r for r in rows if r["split"] == "train"]
    held = [r for r in rows if r["split"] != "train"] + _load(b.CHALLENGE_OUT)
    assert not b.near_duplicates(train, held)
    assert not {b.normalize(r["text"]) for r in train} & {b.normalize(r["text"]) for r in held}
