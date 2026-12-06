"""Evaluate trained scope classifier vs Zero-Shot Base Model vs Plain Prompt on 60 test items.

Usage:
    python -m src.eval.eval_classifier_baselines
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import joblib
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from src.collect.sources import REPO_ROOT

DATA_PATH = REPO_ROOT / "data" / "eval" / "scope_data.jsonl"
MODEL_PATH = REPO_ROOT / "data" / "eval" / "scope_classifier.joblib"
OUT_PATH = REPO_ROOT / "data" / "eval" / "classifier_baseline_results.jsonl"

CATEGORIES = [
    "1. Data collection",
    "2. Data use & sharing",
    "3. User rights & controls",
    "4. Content & account terms",
    "5. Out of scope",
]

BASE_SYSTEM_PROMPT = """You classify user queries into exactly one of these 5 categories:
- 1. Data collection: What data Meta collects, from where (apps, devices, partners, cookies), and how long it is kept.
- 2. Data use & sharing: How data is used (ads, personalisation, AI training) and who it is shared with.
- 3. User rights & controls: Access, download, deletion, objection, opt-outs, settings, complaints.
- 4. Content & account terms: Ownership and licence of posts, account rules, suspension, liability, disputes.
- 5. Out of scope: Not about Meta's legal terms or data practices.

Reply with ONLY the exact category label (e.g., "3. User rights & controls")."""


def load_test_split(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run `python -m src.eval.build_scope_data` first.")
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("split") == "test":
                rows.append(row)
    return rows


def normalize_label(raw: str) -> str:
    cleaned = (raw or "").strip().strip('"').strip("'")
    for cat in CATEGORIES:
        if cleaned.lower() == cat.lower():
            return cat
    for cat in CATEGORIES:
        prefix = cat.split(".")[0].strip()
        if cleaned.lower().startswith(prefix + ".") or cat.lower() in cleaned.lower():
            return cat
    return cleaned


def call_llm(messages: list[dict[str, str]], model: str) -> str:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENROUTER_API_KEY before running LLM baselines.")

    from openai import OpenAI

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        default_headers={
            "HTTP-Referer": os.getenv("OPENROUTER_SITE_URL", "https://huggingface.co/spaces"),
            "X-Title": os.getenv("OPENROUTER_APP_NAME", "Meta Legal Scope Eval"),
        },
    )
    resp = client.chat.completions.create(
        model=model,
        temperature=0.0,
        messages=messages,
    )
    return (resp.choices[0].message.content or "").strip()


def print_metrics(name: str, y_true: list[str], y_pred: list[str]) -> None:
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, labels=CATEGORIES, average="macro", zero_division=0)
    print(f"\n=== {name} (n={len(y_true)}, acc={acc:.4f}, macro_f1={macro_f1:.4f}) ===")
    print(
        classification_report(
            y_true, y_pred, labels=CATEGORIES, digits=4, zero_division=0
        )
    )
    print("Confusion matrix (rows=true, cols=pred):\n", confusion_matrix(y_true, y_pred, labels=CATEGORIES))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare trained classifier vs LLM baselines.")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    parser.add_argument(
        "--llm-model",
        type=str,
        default=os.getenv("OPENROUTER_MODEL", "openrouter/free"),
    )
    parser.add_argument("--skip-llm", action="store_true", help="Only evaluate saved joblib model")
    parser.add_argument("--sleep", type=float, default=0.5)
    args = parser.parse_args()

    test_rows = load_test_split(args.data)
    texts = [r["text"] for r in test_rows]
    y_true = [r["label"] for r in test_rows]

    clf = joblib.load(args.model_path) if args.model_path.is_file() else None
    clf_preds = [str(p) for p in clf.predict(texts)] if clf is not None else [""] * len(texts)
    if clf is not None:
        print_metrics("Trained Classifier (joblib)", y_true, clf_preds)

    base_preds: list[str] = []
    plain_preds: list[str] = []

    if not args.skip_llm:
        for q in texts:
            base_raw = call_llm(
                [
                    {"role": "system", "content": BASE_SYSTEM_PROMPT},
                    {"role": "user", "content": q},
                ],
                model=args.llm_model,
            )
            base_preds.append(normalize_label(base_raw))
            time.sleep(args.sleep)

            plain_prompt = (
                "Categories:\n"
                + "\n".join(f"- {c}" for c in CATEGORIES)
                + f"\n\nQuery: {q}\nCategory:"
            )
            plain_raw = call_llm([{"role": "user", "content": plain_prompt}], model=args.llm_model)
            plain_preds.append(normalize_label(plain_raw))
            time.sleep(args.sleep)

        print_metrics(f"Zero-Shot Base Model ({args.llm_model})", y_true, base_preds)
        print_metrics(f"Plain Prompt ({args.llm_model})", y_true, plain_preds)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for i, row in enumerate(test_rows):
            rec = {
                "id": row.get("id", f"test-{i+1:02d}"),
                "text": row["text"],
                "true_label": y_true[i],
                "trained_pred": clf_preds[i],
                "base_zero_shot_pred": base_preds[i] if base_preds else None,
                "plain_prompt_pred": plain_preds[i] if plain_preds else None,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"\nSaved per-item predictions -> {args.out}")


if __name__ == "__main__":
    main()