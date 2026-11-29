"""Parse saved HTML/PDF snapshots into section-level documents.

Input : data/sources.csv rows with a `local_file` (path relative to data/raw/).
Output: data/processed/docs.jsonl, one JSON object per section:
        {id, doc_id, title, url, section, text, retrieved_at}

`section` is the heading path (e.g. "What information do we collect? > Your activity")
so the RAG can cite document title + section + URL. PDFs get one section per page.
No network access: everything is read from data/raw/.

Usage:
    python -m src.collect.parse
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from bs4 import BeautifulSoup
from pypdf import PdfReader

from src.collect.sources import REPO_ROOT, load_sources

RAW_DIR = REPO_ROOT / "data" / "raw"
OUT_PATH = REPO_ROOT / "data" / "processed" / "docs.jsonl"

HEADINGS = ["h1", "h2", "h3", "h4"]
BLOCKS = ["p", "li", "td", "pre", "blockquote"]
DROP = ["script", "style", "noscript", "svg", "nav", "header", "footer", "form", "button", "iframe"]
MIN_SECTION_CHARS = 40  # drop sections that are only a heading / menu fragment


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def parse_html(html: str) -> tuple[str, list[tuple[str, str]]]:
    """Return (page_title, [(section_path, text), ...]) in document order."""
    soup = BeautifulSoup(html, "lxml")
    page_title = clean(soup.title.get_text()) if soup.title else ""
    for tag in soup(DROP):
        tag.decompose()
    body = soup.body or soup

    sections: list[tuple[str, list[str]]] = []
    path: dict[int, str] = {}  # heading level -> heading text
    current = ("", [])
    for el in body.find_all(HEADINGS + BLOCKS):
        if el.name in HEADINGS:
            level = int(el.name[1])
            path = {lvl: t for lvl, t in path.items() if lvl < level}
            path[level] = clean(el.get_text(" "))
            sections.append(current)
            current = (" > ".join(path[k] for k in sorted(path) if path[k]), [])
        elif el.find_parent(BLOCKS) is None:  # avoid double-counting <p> inside <li>
            text = clean(el.get_text(" "))
            if text:
                current[1].append(text)
    sections.append(current)

    out = [(name, "\n".join(parts)) for name, parts in sections]
    out = [(n, t) for n, t in out if len(t) >= MIN_SECTION_CHARS]
    if not out:  # pages without semantic markup: keep the whole text as one section
        text = clean(body.get_text(" "))
        out = [("", text)] if text else []
    return page_title, out


def parse_pdf(path: Path) -> list[tuple[str, str]]:
    reader = PdfReader(path)
    pages = [(f"Page {i}", clean(p.extract_text() or "")) for i, p in enumerate(reader.pages, 1)]
    return [(n, t) for n, t in pages if t]


def parse_source(row: dict, raw_dir: Path = RAW_DIR) -> list[dict]:
    path = raw_dir / row["local_file"]
    if path.suffix.lower() == ".pdf":
        page_title, sections = "", parse_pdf(path)
    else:
        page_title, sections = parse_html(path.read_text(encoding="utf-8", errors="replace"))
    title = row["title"] or page_title or row["id"]
    return [{"id": f"{row['id']}#{i:03d}", "doc_id": row["id"], "title": title,
             "url": row["url"], "section": name or title, "text": text,
             "retrieved_at": row["retrieved_at"]}
            for i, (name, text) in enumerate(sections)]


def main() -> None:
    records, skipped = [], []
    for row in load_sources():
        if not row["local_file"]:
            skipped.append(row["id"])
            continue
        if not row["retrieved_at"]:
            raise ValueError(f"{row['id']}: retrieved_at is required for every saved document")
        recs = parse_source(row)
        print(f"{row['id']}: {len(recs)} sections")
        records.extend(recs)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n_docs = len({r["doc_id"] for r in records})
    print(f"Wrote {len(records)} sections from {n_docs} documents to {OUT_PATH}")
    if skipped:
        print(f"Not saved yet (no local_file): {', '.join(skipped)}")


if __name__ == "__main__":
    main()
