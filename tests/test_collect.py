"""Offline tests for src/collect (synthetic HTML, no network)."""
from src.collect.links import extract_links, is_candidate
from src.collect.parse import extract_sections, parse_source
from src.collect.robots_check import analyse

HTML = """
<html><head><title>Privacy Policy | Example</title><script>var x=1;</script></head>
<body>
  <nav><a href="/login/">Log in</a></nav>
  <p>This introduction explains what this policy covers and who it applies to.</p>
  <h1>Privacy Policy</h1>
  <h2>What information do we collect?</h2>
  <p>We collect the content you create, such as posts, comments and audio.</p>
  <h3>Your activity</h3>
  <ul><li><p>Apps and features you use, and the actions you take in them.</p></li></ul>
  <h2>How do we use your information?</h2>
  <p>We use information to provide, personalise and improve our products.</p>
  <a href="/privacy/policy/cookies#top">Cookies</a>
  <a href="https://www.facebook.com/settings/privacy">Settings</a>
  <a href="https://example.org/privacy">External</a>
  <a href="mailto:someone@example.com">Mail</a>
</body></html>
"""


def test_parse_html_keeps_heading_paths():
    sections = extract_sections(HTML, page_title="Privacy Policy | Example")
    names = [n for n, _ in sections]
    assert names == [
        "Privacy Policy | Example",  # untitled lead section is named after the page
        "Privacy Policy > What information do we collect?",
        "Privacy Policy > What information do we collect? > Your activity",
        "Privacy Policy > How do we use your information?",
    ]
    text = dict(sections)["Privacy Policy > What information do we collect? > Your activity"]
    assert text.count("Apps and features") == 1  # <p> inside <li> not duplicated
    assert all("var x" not in t and "Log in" not in t for _, t in sections)


def test_parse_source_record_schema(tmp_path):
    (tmp_path / "p.html").write_text(HTML, encoding="utf-8")
    row = {"id": "doc", "title": "Meta Privacy Policy", "url": "https://x/privacy",
           "local_file": "p.html", "retrieved_at": "2026-11-29"}
    recs = parse_source(row, raw_dir=tmp_path)
    assert recs[0]["id"] == "doc#000"
    assert recs[0]["section"] == "Privacy Policy | Example"  # untitled lead section uses the page <title>
    assert set(recs[0]) == {"id", "doc_id", "title", "url", "section", "text", "retrieved_at"}


def test_link_filter():
    links = extract_links(HTML, "https://www.facebook.com/privacy/policy/")
    assert links == {"https://www.facebook.com/privacy/policy/cookies"}
    assert is_candidate("https://www.whatsapp.com/legal/terms-of-service")
    assert not is_candidate("https://www.facebook.com/login/")


def test_robots_analysis():
    text = ("# Collection of data on Facebook through automated means is prohibited\n"
            "User-agent: GPTBot\nDisallow: /\n\nUser-agent: *\nDisallow: /\n")
    r = analyse("mbasic.facebook.com", 200, text, ["https://mbasic.facebook.com/legal/terms/"])
    assert r["collection_notice"] and r["star_rules"] == ["Disallow: /"]
    assert r["urls"][0]["allowed_for_star"] is False

    r = analyse("www.whatsapp.com", 200, "User-agent: *\nDisallow: /settings\n",
                ["https://www.whatsapp.com/legal/privacy-policy"])
    assert r["urls"][0]["allowed_for_star"] is True

    r = analyse("privacycenter.instagram.com", 404, "<html>not found</html>", ["https://x/"])
    assert not r["robots_found"] and r["urls"][0]["allowed_for_star"] is None


def test_notice_detected_across_comment_lines():
    text = ("# Notice: Collection of data on Facebook through automated means is\n"
            "# prohibited unless you have express written permission\nUser-agent: *\nDisallow: /\n")
    assert analyse("www.facebook.com", 200, text, [])["collection_notice"]
