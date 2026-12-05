"""Train and evaluate a baseline label_domain classifier on classifier_data.jsonl.

Usage:
    python -m src.eval.train_domain_classifier
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.collect.sources import REPO_ROOT

CLS_JSONL_PATH = REPO_ROOT / "data" / "eval" / "classifier_data.jsonl"
MODEL_OUT_PATH = REPO_ROOT / "data" / "eval" / "domain_classifier.joblib"


def load_split(path: Path, split: str) -> tuple[list[str], list[str]]:
    texts: list[str] = []
    labels: list[str] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("split") == split:
                texts.append(row["text"])
                labels.append(row["label_domain"])
    return texts, labels


def build_pipeline(model_type: str = "logreg") -> Pipeline:
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=15000,
        sublinear_tf=True,
    )
    if model_type == "svc":
        clf = LinearSVC(class_weight="balanced", random_state=42)
    else:
        clf = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        )
    return Pipeline([("tfidf", vectorizer), ("clf", clf)])


def evaluate_split(name: str, pipe: Pipeline, x: list[str], y: list[str]) -> float:
    if not x:
        print(f"\n[{name}] No examples in split — skipping.")
        return 0.0
    preds = pipe.predict(x)
    macro_f1 = f1_score(y, preds, average="macro", zero_division=0)
    print(f"\n=== {name} (n={len(y)}, macro_f1={macro_f1:.4f}) ===")
    print(classification_report(y, preds, zero_division=0))
    return macro_f1


def main() -> None:
    if not CLS_JSONL_PATH.is_file():
        raise FileNotFoundError(
            f"Missing {CLS_JSONL_PATH}. Run `python -m src.eval.build_eval_sets` first."
        )

    x_train, y_train = load_split(CLS_JSONL_PATH, "train")
    x_val, y_val = load_split(CLS_JSONL_PATH, "val")
    x_test, y_test = load_split(CLS_JSONL_PATH, "test")

    if not x_train:
        raise ValueError("Train split is empty.")

    candidates = {
        "logreg": build_pipeline("logreg"),
        "svc": build_pipeline("svc"),
    }

    best_name = "logreg"
    best_pipe = candidates["logreg"]
    best_score = -1.0

    for name, pipe in candidates.items():
        pipe.fit(x_train, y_train)
        score = evaluate_split(f"val ({name})", pipe, x_val, y_val)
        if score >= best_score:
            best_score = score
            best_name = name
            best_pipe = pipe

    print(f"\nBest validation model: {best_name} (val macro_f1={best_score:.4f})")
    evaluate_split(f"test ({best_name})", best_pipe, x_test, y_test)

    MODEL_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, MODEL_OUT_PATH)
    print(f"\nSaved best classifier pipeline -> {MODEL_OUT_PATH}")


if __name__ == "__main__":
    main()