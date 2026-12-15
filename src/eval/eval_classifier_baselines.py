"""Compare the fine-tuned MiniLM scope classifier with baselines.

Systems (all scored on the held-out test split AND the separately written challenge set):
  * finetuned_minilm  - the model the app uses (models/... or the Hub id)
  * base_minilm       - same encoder, NOT fine-tuned: frozen embeddings + nearest class
                        centroid computed on the train split (the "base model" baseline)
  * tfidf_logreg      - classic word+char TF-IDF + logistic regression, trained on train
  * llm_zero_shot     - LLM with the label definitions in a system prompt ("base model")
  * llm_plain_prompt  - LLM with only the bare list of labels ("plain prompt")
The two LLM systems need OPENROUTER_API_KEY; pass --skip-llm to run offline.

Writes results/classifier_baselines.json and results/classifier_baselines.md.

Usage:
    python -m src.eval.eval_classifier_baselines [--skip-llm]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Callable
from dotenv import load_dotenv
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from src.classifier.labels import CATEGORIES, DEFINITIONS
from src.collect.sources import REPO_ROOT

DATA_PATH = REPO_ROOT / "data" / "eval" / "scope_data.jsonl"
CHALLENGE_PATH = REPO_ROOT / "data" / "eval" / "scope_challenge.jsonl"
RESULTS_DIR = REPO_ROOT / "results"
BASE_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"

ZERO_SHOT_SYSTEM_PROMPT = (
    "You classify user queries into exactly one of these 5 categories:\n"
    + "\n".join(f"- {c}: {DEFINITIONS[c]}" for c in CATEGORIES)
    + '\n\nReply with ONLY the exact category label (e.g., "3. User rights & controls").'
)

load_dotenv()

def load_rows(path: Path, split: str | None = None) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [r for r in rows if split is None or r.get("split") == split]


def normalize_label(raw: str) -> str:
    cleaned = (raw or "").strip().strip('"').strip("'").lower()
    for cat in CATEGORIES:
        if cat.lower() in cleaned:
            return cat
    for cat in CATEGORIES:
        if cleaned.startswith(cat.split(".")[0]):
            return cat
    return "unparsable"


# --------------------------------------------------------------------------- systems
def finetuned_minilm(train: list[dict]) -> Callable[[list[str]], list[str]]:
    from src.classifier.scope_router import MiniLMScopeClassifier

    clf = MiniLMScopeClassifier()
    print(f"Fine-tuned model: {clf.model_id}")
    return lambda texts: [clf.classify(t)["label"] for t in texts]


def base_minilm(train: list[dict]) -> Callable[[list[str]], list[str]]:
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE_ENCODER)
    enc = AutoModel.from_pretrained(BASE_ENCODER).eval()

    def embed(texts: list[str]) -> np.ndarray:
        batch = tok(texts, padding=True, truncation=True, max_length=64, return_tensors="pt")
        with torch.no_grad():
            out = enc(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).float()
        vec = (out * mask).sum(1) / mask.sum(1)
        return torch.nn.functional.normalize(vec, dim=-1).numpy()

    train_vecs = embed([r["text"] for r in train])
    labels = np.array([r["label"] for r in train])
    centroids = np.stack([train_vecs[labels == c].mean(0) for c in CATEGORIES])
    return lambda texts: [CATEGORIES[i] for i in np.argmax(embed(texts) @ centroids.T, axis=1)]


def tfidf_logreg(train: list[dict]) -> Callable[[list[str]], list[str]]:
    from src.eval.train_scope_classifier import build_pipeline

    pipe = build_pipeline("logreg").fit([r["text"] for r in train], [r["label"] for r in train])
    return lambda texts: [str(p) for p in pipe.predict(texts)]


def _llm(messages_fn: Callable[[str], list[dict]], model: str, sleep: float):
    from openai import OpenAI

    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])

    def predict(texts: list[str]) -> list[str]:
        preds = []
        for t in texts:
            resp = client.chat.completions.create(model=model, temperature=0.0, messages=messages_fn(t))
            preds.append(normalize_label(resp.choices[0].message.content or ""))
            time.sleep(sleep)
        return preds

    return predict


# --------------------------------------------------------------------------- scoring
def score(y_true: list[str], y_pred: list[str]) -> dict[str, float]:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=CATEGORIES, average="macro", zero_division=0)), 4),
        # Share of in-scope questions wrongly sent to "Out of scope": in the app these
        # would be refused, so this is the costliest error.
        "in_scope_refused": round(
            float(np.mean([p == CATEGORIES[-1] for t, p in zip(y_true, y_pred) if t != CATEGORIES[-1]])), 4
        ),
    }


def write_markdown(results: dict[str, Any], path: Path) -> None:
    lines = [
        "# Scope classifier: fine-tuned MiniLM vs baselines",
        "",
        "Generated by `python -m src.eval.eval_classifier_baselines`. Test = 60 held-out items "
        "(12 per class); challenge = 50 separately written, messier queries. Neither was used for training.",
        "",
        "| System | Test acc | Test macro-F1 | Challenge acc | Challenge macro-F1 | In-scope refused (challenge) |",
        "|---|---|---|---|---|---|",
    ]
    for name, r in results.items():
        t, c = r["test"], r["challenge"]
        lines.append(
            f"| {name} | {t['accuracy']:.3f} | {t['macro_f1']:.3f} | {c['accuracy']:.3f} | "
            f"{c['macro_f1']:.3f} | {c['in_scope_refused']:.3f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare fine-tuned classifier vs baselines.")
    parser.add_argument("--skip-llm", action="store_true", help="Skip the two OpenRouter baselines")
    parser.add_argument("--llm-model", default=os.getenv("OPENROUTER_MODEL", "openrouter/free"))
    parser.add_argument("--sleep", type=float, default=0.5)
    args = parser.parse_args()

    train = load_rows(DATA_PATH, "train")
    eval_sets = {"test": load_rows(DATA_PATH, "test"), "challenge": load_rows(CHALLENGE_PATH)}

    systems: dict[str, Callable[[list[dict]], Callable[[list[str]], list[str]]]] = {
        "Fine-tuned MiniLM (ours)": finetuned_minilm,
        "Base MiniLM, not fine-tuned (centroids)": base_minilm,
        "TF-IDF + logistic regression": tfidf_logreg,
    }
    if not args.skip_llm:
        if not os.getenv("OPENROUTER_API_KEY"):
            raise SystemExit("OPENROUTER_API_KEY not set: export it or pass --skip-llm.")
        labels = "\n".join(f"- {c}" for c in CATEGORIES)
        systems[f"LLM zero-shot with definitions ({args.llm_model})"] = lambda _: _llm(
            lambda q: [{"role": "system", "content": ZERO_SHOT_SYSTEM_PROMPT}, {"role": "user", "content": q}],
            args.llm_model, args.sleep,
        )
        systems[f"LLM plain prompt ({args.llm_model})"] = lambda _: _llm(
            lambda q: [{"role": "user", "content": f"Categories:\n{labels}\n\nQuery: {q}\nCategory:"}],
            args.llm_model, args.sleep,
        )

    results: dict[str, Any] = {}
    predictions: dict[str, Any] = {}
    for name, factory in systems.items():
        predict = factory(train)
        results[name] = {}
        for set_name, rows in eval_sets.items():
            preds = predict([r["text"] for r in rows])
            results[name][set_name] = score([r["label"] for r in rows], preds)
            predictions.setdefault(set_name, {})[name] = preds
        print(f"{name:55s} test={results[name]['test']}  challenge={results[name]['challenge']}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "classifier_baselines.json").write_text(
        json.dumps({"metrics": results, "predictions": predictions}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_markdown(results, RESULTS_DIR / "classifier_baselines.md")
    print(f"\nWrote {RESULTS_DIR / 'classifier_baselines.md'}")


if __name__ == "__main__":
    main()
