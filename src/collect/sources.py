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
        keys = []
        rows = []
        i = 0
        for line in f:
            row_dict = {}
            if i == 0:
                keys = line.split(";")
                i+=1
            else:
                cand = line.split(";")
                for i in range(len(keys)):
                    row_dict[keys[i]] = cand[i]
                    rows.append(row_dict)
                i+=1

        return rows
