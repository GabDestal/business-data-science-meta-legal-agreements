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

import csv
import json
import re
from pathlib import Path

from bs4 import BeautifulSoup
from pypdf import PdfReader

from src.collect.sources import REPO_ROOT
from src.collect.sources import load_sources

RAW_DIR = REPO_ROOT / "data" / "raw"
SOURCES_PATH = REPO_ROOT / "data" / "sources.csv"
OUT_PATH = REPO_ROOT / "data" / "processed" / "docs.jsonl"

HEADINGS = ["h1", "h2", "h3", "h4", "h5", "h6"]
BLOCKS = ["p", "li", "td", "pre", "blockquote"]
INLINE_FALLBACKS = ["b", "span"]
DROP = ["script", "style", "noscript", "svg", "nav", "header", "footer", "form", "button", "iframe"]
MIN_SECTION_CHARS = 40
MIN_SECTION_CHARS = 40  # drop sections that are only a heading / menu fragment


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()

import re


def split_unheaded_text(text: str, page_title: str, max_chars: int = 1800) -> list[tuple[str, str]]:
    """Fallback splitter when an HTML/PDF page has no h1-h6 headings."""
    text = text.strip()
    if not text:
        return []

    # Split on sentence boundaries or numbered items while keeping chunks readable for RAG
    sentences = re.split(r"(?<=[.!?])\s+", text)
    sections: list[tuple[str, str]] = []
    buf: list[str] = []
    buf_len = 0

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if buf and buf_len + len(sent) + 1 > max_chars and buf_len >= MIN_SECTION_CHARS:
            chunk = " ".join(buf).strip()
            label = f"{page_title} (Part {len(sections) + 1})" if page_title else f"Part {len(sections) + 1}"
            sections.append((label, chunk))
            buf = [sent]
            buf_len = len(sent)
        else:
            buf.append(sent)
            buf_len += len(sent) + 1

    if buf:
        chunk = " ".join(buf).strip()
        if len(chunk) >= MIN_SECTION_CHARS or not sections:
            label = (
                f"{page_title} (Part {len(sections) + 1})"
                if sections and page_title
                else (page_title or "Section 1")
            )
            sections.append((label, chunk))

    return sections

def resolve_raw_file(raw_dir: Path, local_file: str) -> Path:
    cleaned = local_file.strip()
    candidate = raw_dir / cleaned
    if candidate.is_file():
        return candidate
    if candidate.suffix == "":
        for ext in (".html", ".htm", ".pdf"):
            with_ext = candidate.with_suffix(ext)
            if with_ext.is_file():
                return with_ext
    raise FileNotFoundError(f"Could not find raw file for local_file={local_file!r} in {raw_dir}")




def _is_leaf_inline_fallback(el) -> bool:
    """True for <b>/<span> nodes outside headings/blocks that don't wrap blocks or headings."""
    if el.name not in INLINE_FALLBACKS:
        return False
    if el.find_parent(HEADINGS + BLOCKS + INLINE_FALLBACKS) is not None:
        return False
    return el.find(HEADINGS + BLOCKS) is None


def extract_sections(html: str, page_title: str = "") -> list[tuple[str, str]]:
    """Return a list of (heading_path, section_text) pairs in document order."""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(DROP):
        tag.decompose()
    body = soup.body or soup

    sections: list[tuple[str, str]] = []
    path: dict[int, str] = {}
    current_heading = page_title
    current_blocks: list[str] = []

    def flush() -> None:
        text = "\n".join(current_blocks).strip()
        if len(text) >= MIN_SECTION_CHARS:
            sections.append((current_heading or "General", text))

    for el in body.find_all(HEADINGS + BLOCKS + INLINE_FALLBACKS):
        if el.name in HEADINGS:
            flush()
            level = int(el.name[1])
            heading_text = clean(el.get_text(" "))
            path = {lvl: h for lvl, h in path.items() if lvl < level}
            if heading_text:
                path[level] = heading_text
            current_heading = " > ".join(path[k] for k in sorted(path)) or page_title
            current_blocks = []

        elif (
            el.name in BLOCKS
            and el.find_parent(BLOCKS) is None
            and el.find_parent(HEADINGS) is None
        ):
            txt = clean(el.get_text(" "))
            if txt:
                current_blocks.append(txt)

        elif _is_leaf_inline_fallback(el):
            txt = clean(el.get_text(" "))
            if txt:
                current_blocks.append(txt)

    flush()

    if len(sections) <= 1:
        full_text = "\n\n".join(t for _, t in sections) if sections else clean(body.get_text(" "))
        split_secs = split_unheaded_text(full_text, page_title=page_title)
        if len(split_secs) > len(sections):
            return split_secs

    return sections

def parse_pdf(path: Path) -> list[tuple[str, str]]:
    reader = PdfReader(path)
    pages = [(f"Page {i}", clean(p.extract_text() or "")) for i, p in enumerate(reader.pages, 1)]
    return [(n, t) for n, t in pages if t]


def parse_source(row: dict, raw_dir: Path = RAW_DIR) -> list[dict]:
    path = resolve_raw_file(raw_dir, row["local_file"])
    if path.suffix.lower() == ".pdf":
        page_title = ""
        sections = parse_pdf(path)
    else:
        html = path.read_text(encoding="utf-8", errors="replace")
        soup = BeautifulSoup(html, "lxml")
        page_title = clean(soup.title.get_text()) if soup.title else ""
        sections = extract_sections(html, page_title=page_title)

    title = (row.get("title") or "").strip() or page_title or row["id"]
    return [
        {
            "id": f"{row['id']}#{i:03d}",
            "doc_id": row["id"],
            "title": title,
            "url": row["url"],
            "section": name or title,
            "text": text,
            "retrieved_at": row["retrieved_at"],
        }
        for i, (name, text) in enumerate(sections)
    ]


def main() -> None:
    records, skipped = [], []
    seen_records: set[tuple[str, str, str]] = set()
    for row in load_sources():
        row_id = (row.get("id") or "").strip()
        if not row_id or row_id in seen_records:
            continue
        local_file = (row.get("local_file") or "").strip()
        if not local_file:
            skipped.append(row["id"])
            continue
        retrieved_at = (row.get("retrieved_at") or "").strip()
        if not retrieved_at:
            raise ValueError(f"{row['id']}: retrieved_at is required for every saved document")

        recs = parse_source(row)
        unique_recs = []
        for r in recs:
            key = (r["doc_id"], r["section"], r["text"])
            if key not in seen_records:
                seen_records.add(key)
                unique_recs.append(r)

        print(f"{row['id']}: {len(unique_recs)} sections")
        records.extend(unique_recs)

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
