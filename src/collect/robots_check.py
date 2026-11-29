"""Check robots.txt for every domain used in the corpus, before anything is collected.

For each domain in data/sources.csv (plus any --extra-domain), this script:
  * downloads robots.txt (a single request per domain),
  * checks whether a generic crawler (User-agent: *) may fetch each source URL,
  * flags Meta's "automated collection is prohibited" notice in the file header,
and writes results/robots_report.json and results/robots_report.md.

The report documents why the corpus is built from manually saved snapshots
rather than a crawler. This script fetches robots.txt only, never the pages.

Note: urllib.robotparser does prefix matching only and ignores wildcard rules
such as "Disallow: /*.php". The legal/policy URLs we check have no such patterns,
but read the raw rules (saved in the JSON) before relying on an "allowed" result.

Usage:
    python -m src.collect.robots_check
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse
from urllib.robotparser import RobotFileParser

import requests

from src.collect.sources import REPO_ROOT, load_sources

USER_AGENT = "understand-better-robots-check/0.1 (university project; robots.txt only)"
NOTICE_MARKER = "automated means is prohibited"
RESULTS_DIR = REPO_ROOT / "results"
# Domains that outbound links from the seed pages lead to; checked even before
# any of their pages are added to data/sources.csv.
DEFAULT_DOMAINS = ["www.facebook.com", "mbasic.facebook.com", "transparency.meta.com",
                   "help.instagram.com", "privacycenter.instagram.com",
                   "www.whatsapp.com", "www.meta.com"]


def fetch_robots(domain: str, timeout: int = 15) -> tuple[int, str]:
    resp = requests.get(f"https://{domain}/robots.txt",
                        headers={"User-Agent": USER_AGENT}, timeout=timeout)
    return resp.status_code, resp.text


def analyse(domain: str, status: int, text: str, urls: list[str]) -> dict:
    """Pure function (no network): evaluate robots.txt text for a list of URLs."""
    is_robots = status == 200 and "<html" not in text[:500].lower()
    parser = RobotFileParser()
    parser.parse(text.splitlines() if is_robots else [])
    star_rules = _star_block(text) if is_robots else []
    return {
        "domain": domain,
        "status": status,
        "robots_found": is_robots,
        "collection_notice": NOTICE_MARKER in _comment_text(text),
        "star_rules": star_rules,
        "urls": [{"url": u, "allowed_for_star": parser.can_fetch("*", u) if is_robots else None}
                 for u in urls],
    }


def _comment_text(text: str) -> str:
    """All '#' comments joined into one lowercase line (notices wrap across lines)."""
    comments = [ln.split("#", 1)[1] for ln in text.splitlines() if "#" in ln]
    return " ".join(" ".join(comments).lower().split())


def _star_block(text: str) -> list[str]:
    """Return the raw Allow/Disallow lines of the 'User-agent: *' group."""
    rules, in_star = [], False
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        key, _, value = line.partition(":")
        key, value = key.strip().lower(), value.strip()
        if key == "user-agent":
            in_star = value == "*"
        elif in_star and key in ("allow", "disallow"):
            rules.append(f"{key.capitalize()}: {value}")
    return rules


def to_markdown(report: dict) -> str:
    lines = [f"# robots.txt check ({report['checked_at']})", "",
             f"User agent evaluated: `*` (generic crawler). Fetcher UA: `{USER_AGENT}`.", "",
             "| Domain | robots.txt | Meta collection notice | `*` rules | URL | Allowed for `*` |",
             "|---|---|---|---|---|---|"]
    for d in report["domains"]:
        found = f"HTTP {d['status']}" + ("" if d["robots_found"] else " (none)")
        notice = "yes" if d["collection_notice"] else "no"
        rules = d["star_rules"]
        summary = "; ".join(rules[:3]) + (f"; ... (+{len(rules) - 3})" if len(rules) > 3 else "")
        for u in d["urls"]:
            allowed = {True: "yes", False: "**no**", None: "unknown"}[u["allowed_for_star"]]
            lines.append(f"| {d['domain']} | {found} | {notice} | {summary or '-'} "
                         f"| {u['url']} | {allowed} |")
    lines += ["", "Decision: corpus is built from manually saved snapshots (see src/collect/README.md)."]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--extra-domain", action="append", default=[],
                    help="Additional domain to check (repeatable).")
    args = ap.parse_args()

    by_domain: dict[str, list[str]] = {}
    for row in load_sources():
        by_domain.setdefault(urlparse(row["url"]).netloc, []).append(row["url"])
    for d in DEFAULT_DOMAINS + args.extra_domain:
        by_domain.setdefault(d, [])
    for domain, urls in by_domain.items():
        if not urls:  # no sources yet: probe the site root
            urls.append(f"https://{domain}/")

    report = {"checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "domains": []}
    for domain, urls in sorted(by_domain.items()):
        status, text = fetch_robots(domain)
        report["domains"].append(analyse(domain, status, text, urls))
        print(f"{domain}: HTTP {status}")

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "robots_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (RESULTS_DIR / "robots_report.md").write_text(to_markdown(report), encoding="utf-8")
    print(f"Wrote {RESULTS_DIR / 'robots_report.md'}")


if __name__ == "__main__":
    main()
