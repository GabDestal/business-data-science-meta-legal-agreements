# src/collect: building the corpus

## Why there is no crawler

`python -m src.collect.robots_check` writes `results/robots_report.md`. At the time of
setup (2026-11-29):

- `www.facebook.com`, `mbasic.facebook.com`, `m.facebook.com`: `User-agent: *` → `Disallow: /`.
  Both seed pages are disallowed.
- `transparency.meta.com`, `help.instagram.com`, `www.whatsapp.com`, `www.meta.com`: legal
  paths are not disallowed for `*`, **but** every file opens with Meta's notice that
  *"collection of data … through automated means is prohibited unless you have express
  written permission"*.
- `privacycenter.instagram.com`: no robots.txt (404).

We therefore collect **manually**. A person opens each page in a normal browser and saves
it. The code only parses files on disk.

## Workflow

1. **Add a row to `data/sources.csv`** for each public, non-login legal/policy page:
   `id` (short, unique, e.g. `ig-terms`), `title`, `product`, `doc_type`, `url`.
2. **Save the page** into `data/raw/` (browser: *Save page as → Webpage, HTML only*, or
   *Print → Save as PDF* if the HTML is empty or JS-rendered). Name it `<id>.html` / `<id>.pdf`.
3. **Fill in** `local_file`, `retrieved_at` (YYYY-MM-DD) and `saved_by` in the CSV.
4. *(Optional)* find more pages: run `extract_links.js` in the DevTools console of the page
   you are viewing, or `python -m src.collect.links` on the saved snapshots. Review the
   candidates by hand before adding them.
5. **Parse:** `python -m src.collect.parse` → `data/processed/docs.jsonl`.

Target: **≥ 30 documents**. Good public sources include the Facebook Terms and Privacy Policy
(and their linked pages: Cookies Policy, Community Standards, Commercial Terms, …), the
Meta Privacy Center, Transparency Center (generative AI, ads, data), Instagram Terms and
Privacy Policy, and the WhatsApp Terms and Privacy Policy.

## Output schema (`docs.jsonl`)

| field | description |
|---|---|
| `id` | `<doc_id>#<section index>` |
| `doc_id` | id from `sources.csv` |
| `title` | document title |
| `url` | source URL (used in citations) |
| `section` | heading path, e.g. `What information do we collect? > Your activity` |
| `text` | cleaned section text |
| `retrieved_at` | date the snapshot was saved |
