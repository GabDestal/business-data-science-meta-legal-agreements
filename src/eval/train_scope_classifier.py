"""TF-IDF baseline for the 5-category scope classifier (the app uses the MiniLM model).

The comparison table is produced by src.eval.eval_classifier_baselines, which reuses
build_pipeline() from here; this script is kept to inspect the baseline on its own.

Usage:
    python -m src.eval.train_scope_classifier
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.collect.sources import REPO_ROOT

DATA_PATH = REPO_ROOT / "data" / "eval" / "scope_data.jsonl"
MODEL_OUT = REPO_ROOT / "models" / "tfidf_scope_classifier.joblib"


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
                labels.append(row["label"])
    return texts, labels


def build_pipeline(kind: str = "logreg") -> Pipeline:
    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2
                ),
            ),
        ]
    )
    clf = (
        LinearSVC(class_weight="balanced", random_state=42)
        if kind == "svc"
        else LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    )
    return Pipeline([("features", features), ("clf", clf)])


def eval_split(name: str, pipe: Pipeline, x: list[str], y: list[str]) -> float:
    preds = pipe.predict(x)
    macro_f1 = f1_score(y, preds, average="macro", zero_division=0)
    print(f"\n=== {name} (n={len(y)}, macro_f1={macro_f1:.4f}) ===")
    print(classification_report(y, preds, zero_division=0))
    print("Confusion matrix:\n", confusion_matrix(y, preds))
    return macro_f1


def main() -> None:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Missing {DATA_PATH}. Run `python -m src.eval.build_scope_data` first.")

    x_train, y_train = load_split(DATA_PATH, "train")
    x_val, y_val = load_split(DATA_PATH, "val")
    x_test, y_test = load_split(DATA_PATH, "test")

    best_pipe = None
    best_score = -1.0
    best_name = ""

    for kind in ("logreg", "svc"):
        pipe = build_pipeline(kind)
        pipe.fit(x_train, y_train)
        score = eval_split(f"val ({kind})", pipe, x_val, y_val)
        if score > best_score:
            best_score = score
            best_pipe = pipe
            best_name = kind

    assert best_pipe is not None
    print(f"\nSelected best model on val: {best_name} (val macro_f1={best_score:.4f})")
    eval_split(f"held-out test ({best_name})", best_pipe, x_test, y_test)

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, MODEL_OUT)
    print(f"\nSaved classifier -> {MODEL_OUT}")


if __name__ == "__main__":
    main()