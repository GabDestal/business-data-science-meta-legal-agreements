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
    """One dict per source row. The file is ';'-separated with quoted notes."""
    with open(path, newline="", encoding="utf-8") as f:
        return [
            {k.strip(): (v or "").strip() for k, v in row.items() if k}
            for row in csv.DictReader(f, delimiter=";")
        ]
