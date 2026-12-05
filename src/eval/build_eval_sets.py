"""Build RAG evaluation questions and classifier training/eval data from docs.jsonl.

Usage:
    python -m src.eval.build_eval_sets
"""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path

from src.collect.sources import REPO_ROOT

DOCS_PATH = REPO_ROOT / "data" / "processed" / "docs.jsonl"
EVAL_DIR = REPO_ROOT / "data" / "eval"
RAG_TEST_PATH = EVAL_DIR / "rag_test.jsonl"
CLS_JSONL_PATH = EVAL_DIR / "classifier_data.jsonl"
CLS_CSV_PATH = EVAL_DIR / "classifier_data.csv"

def assign_doc_splits(
    by_doc: dict[str, list[dict]],
    domain_fn,
    seed: int = 42,
) -> dict[str, str]:
    """Assign each doc_id to train/val/test stratified by label_domain."""
    rng = random.Random(seed)
    by_domain: dict[str, list[str]] = {}
    for doc_id, secs in sorted(by_doc.items()):
        title = secs[0].get("title", doc_id) if secs else doc_id
        dom = domain_fn(doc_id, title)
        by_domain.setdefault(dom, []).append(doc_id)

    doc_to_split: dict[str, str] = {}
    for dom, doc_ids in sorted(by_domain.items()):
        shuffled = list(doc_ids)
        rng.shuffle(shuffled)
        n = len(shuffled)
        if n == 1:
            # Single-doc domains stay in train so val/test don't miss classes or leak sub-chunks
            doc_to_split[shuffled[0]] = "train"
        elif n == 2:
            doc_to_split[shuffled[0]] = "train"
            doc_to_split[shuffled[1]] = "test"
        else:
            for idx, did in enumerate(shuffled):
                frac = idx / n
                if frac < 0.7:
                    doc_to_split[did] = "train"
                elif frac < 0.85:
                    doc_to_split[did] = "val"
                else:
                    doc_to_split[did] = "test"
    return doc_to_split

def infer_domain(doc_id: str, title: str) -> str:
    """Map doc_id / title to a clean policy category for classification."""
    key = f"{doc_id} {title}".lower()
    if "privacy" in key:
        return "privacy"
    if "cookie" in key:
        return "cookies"
    if "community" in key or "standard" in key:
        return "community_standards"
    if "commercial" in key:
        return "commercial_terms"
    if "no-ads" in key or "no ads" in key:
        return "no_ads_terms"
    if "ai" in key:
        return "ai_terms"
    if "product" in key or "companie" in key:
        return "products_and_companies"
    if "term" in key:
        return "terms_of_service"
    return "other"


def load_docs(path: Path = DOCS_PATH) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run `python -m src.collect.parse` first.")
    rows: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_rag_test_set(docs: list[dict], max_per_doc: int = 8, seed: int = 42) -> list[dict]:
    """Create grounded (question, expected_chunk_ids, metadata) items from sections."""
    rng = random.Random(seed)
    by_doc: dict[str, list[dict]] = {}
    for rec in docs:
        by_doc.setdefault(rec["doc_id"], []).append(rec)

    test_items: list[dict] = []
    q_idx = 1

    for doc_id, sections in sorted(by_doc.items()):
        # Skip tiny or boilerplate-only sections when sampling evaluation questions
        candidates = [s for s in sections if len(s.get("text", "").strip()) >= 120] or sections
        rng.shuffle(candidates)
        picked = candidates[:max_per_doc]

        for sec in picked:
            title = sec.get("title", doc_id)
            section_name = sec.get("section", title)
            leaf_heading = section_name.split(" > ")[-1].strip()
            snippet = " ".join(sec.get("text", "").split())[:220]

            # Build a natural question from the heading + document title
            if leaf_heading.endswith("?"):
                question = f"[{title}] {leaf_heading}"
            elif "(Part " in leaf_heading:
                question = f"What does {title} state in {leaf_heading} regarding: {snippet[:90]}...?"
            else:
                question = f"What does {title} say under '{leaf_heading}'?"

            test_items.append(
                {
                    "query_id": f"q-{q_idx:04d}",
                    "question": question,
                    "doc_id": doc_id,
                    "title": title,
                    "expected_section": section_name,
                    "expected_chunk_ids": [sec["id"]],
                    "reference_excerpt": snippet,
                    "url": sec.get("url", ""),
                }
            )
            q_idx += 1

    return test_items


def build_classifier_data(docs: list[dict], seed: int = 42) -> list[dict]:
    """Stratify sections per label_domain into train/val/test when doc counts per domain are small."""
    rng = random.Random(seed)
    by_domain: dict[str, list[dict]] = {}

    for rec in docs:
        doc_id = rec["doc_id"]
        title = rec.get("title", doc_id)
        dom = infer_domain(doc_id, title)
        section_name = rec.get("section", title)
        body_text = " ".join(rec.get("text", "").split())

        row = {
            "id": rec["id"],
            "text": f"Section: {section_name} | Text: {body_text[:1500]}",
            "label_doc_id": doc_id,
            "label_domain": dom,
            "section": section_name,
        }
        by_domain.setdefault(dom, []).append(row)

    dataset: list[dict] = []
    for dom, items in sorted(by_domain.items()):
        shuffled = list(items)
        rng.shuffle(shuffled)
        n = len(shuffled)

        for idx, row in enumerate(shuffled):
            if n < 3:
                split = "train"
            else:
                frac = idx / n
                if frac < 0.7:
                    split = "train"
                elif frac < 0.85:
                    split = "val"
                else:
                    split = "test"

            out_row = dict(row)
            out_row["split"] = split
            dataset.append(out_row)

    return dataset


def main() -> None:
    docs = load_docs()
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    rag_items = build_rag_test_set(docs)
    with open(RAG_TEST_PATH, "w", encoding="utf-8") as f:
        for item in rag_items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    cls_items = build_classifier_data(docs)
    with open(CLS_JSONL_PATH, "w", encoding="utf-8") as f:
        for row in cls_items:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(CLS_CSV_PATH, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["id", "split", "label_domain", "label_doc_id", "section", "text"],
        )
        writer.writeheader()
        for row in cls_items:
            writer.writerow({k: row[k] for k in writer.fieldnames})

    print(f"Wrote {len(rag_items)} RAG eval queries -> {RAG_TEST_PATH}")
    print(f"Wrote {len(cls_items)} classifier examples -> {CLS_JSONL_PATH} and {CLS_CSV_PATH}")


if __name__ == "__main__":
    main()