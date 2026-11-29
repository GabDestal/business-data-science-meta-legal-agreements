"""List candidate legal/policy links found in saved snapshots (offline).

Python counterpart of extract_links.js: reads the HTML files already saved in
data/raw/, extracts outbound links, keeps only legal/policy pages and prints
those not yet in data/sources.csv. A human then reviews them and saves the
pages manually. Nothing is fetched.

Usage:
    python -m src.collect.links            # -> results/candidate_links.txt
"""
from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import urljoin, urlparse, urlunparse

from bs4 import BeautifulSoup

from src.collect.sources import REPO_ROOT, load_sources

RAW_DIR = REPO_ROOT / "data" / "raw"
OUT_PATH = REPO_ROOT / "results" / "candidate_links.txt"

META_DOMAINS = ("facebook.com", "meta.com", "instagram.com", "whatsapp.com", "messenger.com")
LEGAL_PATTERN = re.compile(r"/(legal|terms|privacy|policy|policies|cookies?|community-standards)",
                           re.IGNORECASE)
LOGIN_PATTERN = re.compile(r"/(login|checkpoint|settings|recover|dialog)", re.IGNORECASE)


def normalise(href: str, base: str) -> str | None:
    url = urlparse(urljoin(base, href))
    if url.scheme not in ("http", "https"):
        return None
    return urlunparse(url._replace(fragment=""))


def is_candidate(url: str) -> bool:
    p = urlparse(url)
    host_ok = any(p.netloc == d or p.netloc.endswith("." + d) for d in META_DOMAINS)
    return (host_ok and bool(LEGAL_PATTERN.search(p.path))
            and not LOGIN_PATTERN.search(p.path))


def extract_links(html: str, base: str) -> set[str]:
    soup = BeautifulSoup(html, "lxml")
    links = {normalise(a["href"], base) for a in soup.find_all("a", href=True)}
    return {u for u in links if u and is_candidate(u)}


def main() -> None:
    sources = load_sources()
    known = {s["url"].rstrip("/") for s in sources}
    found: set[str] = set()
    for row in sources:
        if row["local_file"] and not row["local_file"].lower().endswith(".pdf"):
            html = (RAW_DIR / row["local_file"]).read_text(encoding="utf-8", errors="replace")
            found |= extract_links(html, row["url"])
    new = sorted(u for u in found if u.rstrip("/") not in known)
    OUT_PATH.parent.mkdir(exist_ok=True)
    OUT_PATH.write_text("\n".join(new) + ("\n" if new else ""), encoding="utf-8")
    print(f"{len(new)} new candidate links -> {OUT_PATH}")


if __name__ == "__main__":
    main()
