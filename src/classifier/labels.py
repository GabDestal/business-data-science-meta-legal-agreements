"""Single source of truth for the 5 scope categories.

Every script (data builder, trainers, evaluation, app) imports from here so the
label strings and their order can never drift apart.
"""
from __future__ import annotations

CATEGORIES: list[str] = [
    "1. Data collection",
    "2. Data use & sharing",
    "3. User rights & controls",
    "4. Content & account terms",
    "5. Out of scope",
]
OUT_OF_SCOPE = CATEGORIES[-1]

LABEL2ID: dict[str, int] = {label: i for i, label in enumerate(CATEGORIES)}
ID2LABEL: dict[int, str] = {i: label for i, label in enumerate(CATEGORIES)}

# One-line definitions, shared by the LLM baselines and the app's help text.
DEFINITIONS: dict[str, str] = {
    CATEGORIES[0]: "What data Meta collects, from where (apps, devices, partners, cookies) and how long it is kept.",
    CATEGORIES[1]: "How data is used (ads, personalisation, AI training) and who it is shared with.",
    CATEGORIES[2]: "Access, download, deletion, objection, opt-outs, settings, complaints, appeals.",
    CATEGORIES[3]: "Ownership and licence of posts, account rules, suspension, community standards, liability, disputes.",
    CATEGORIES[4]: "Not about Meta's legal terms or data practices (including product how-tos and other companies).",
}


def label_from_code(code: str | int) -> str:
    """Map the numeric code used in the TSV files ("1".."5") to the full label."""
    return CATEGORIES[int(code) - 1]
