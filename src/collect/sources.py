"""Read/write the curated source list (data/sources.csv): the single source of truth
for which documents are in the corpus, where they came from and when they were saved."""
from __future__ import annotations

import csv
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCES_CSV = REPO_ROOT / "data" / "sources.csv"

FIELDS = ["id", "title", "product", "doc_type", "url", "local_file",
          "retrieved_at", "saved_by", "notes"]


def load_sources(path: Path = SOURCES_CSV) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ids = [r["id"] for r in rows]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"Duplicate ids in {path}: {sorted(dupes)}")
    return rows
