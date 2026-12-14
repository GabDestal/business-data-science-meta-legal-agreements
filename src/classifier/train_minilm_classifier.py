"""Fine-tune a MiniLM sequence classifier on scope_data.jsonl (280 / 60 / 60 split).

The model is selected on the validation split (macro-F1) and reported once on the
held-out test split and on the separately written challenge set. Metrics and
per-item predictions are written to results/ so the report can cite them.

Usage:
    python -m src.classifier.train_minilm_classifier
    python -m src.classifier.train_minilm_classifier --push-to-hub your-hf-user/meta-scope-minilm
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.classifier.labels import CATEGORIES, ID2LABEL, LABEL2ID
from src.collect.sources import REPO_ROOT

DATA_PATH = REPO_ROOT / "data" / "eval" / "scope_data.jsonl"
CHALLENGE_PATH = REPO_ROOT / "data" / "eval" / "scope_challenge.jsonl"
# A MiniLM already trained for sentence similarity: far better starting point on
# 280 short questions than the raw distilled microsoft/MiniLM checkpoints.
DEFAULT_BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_OUT_DIR = REPO_ROOT / "models" / "minilm-scope-classifier"
RESULTS_PATH = REPO_ROOT / "results" / "classifier_minilm.json"


class ScopeDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any, max_len: int = 64) -> None:
        self.encodings = tokenizer([r["text"] for r in rows], truncation=True, max_length=max_len)
        self.labels = [LABEL2ID[r["label"]] for r in rows]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def load_rows(path: Path, split: str | None = None) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return [r for r in rows if split is None or r.get("split") == split]


def compute_metrics(eval_pred: Any) -> dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }


def score(name: str, rows: list[dict[str, Any]], preds: list[str]) -> dict[str, Any]:
    y_true = [r["label"] for r in rows]
    acc = accuracy_score(y_true, preds)
    macro_f1 = f1_score(y_true, preds, labels=CATEGORIES, average="macro", zero_division=0)
    print(f"\n=== {name} (n={len(rows)}, acc={acc:.3f}, macro_f1={macro_f1:.3f}) ===")
    print(classification_report(y_true, preds, labels=CATEGORIES, digits=3, zero_division=0))
    return {
        "n": len(rows),
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "confusion_matrix": confusion_matrix(y_true, preds, labels=CATEGORIES).tolist(),
        "errors": [
            {"text": r["text"], "true": r["label"], "pred": p}
            for r, p in zip(rows, preds)
            if r["label"] != p
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MiniLM on the 5-category scope dataset.")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--challenge", type=Path, default=CHALLENGE_PATH)
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--results", type=Path, default=RESULTS_PATH)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--push-to-hub", type=str, default="")
    args = parser.parse_args()

    set_seed(args.seed)
    train_rows = load_rows(args.data, "train")
    val_rows = load_rows(args.data, "val")
    test_rows = load_rows(args.data, "test")
    challenge_rows = load_rows(args.challenge) if args.challenge.is_file() else []

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=len(CATEGORIES),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    total_steps = math.ceil(len(train_rows) / args.batch_size) * args.epochs
    training_args = TrainingArguments(
        output_dir=str(args.out_dir / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        learning_rate=args.lr,
        warmup_steps=int(0.1 * total_steps),  # int works on transformers 4.x and 5.x
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=64,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        logging_steps=10,
        report_to="none",
        save_total_limit=1,
        seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ScopeDataset(train_rows, tokenizer),
        eval_dataset=ScopeDataset(val_rows, tokenizer),
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.train()

    def predict(rows: list[dict[str, Any]]) -> list[str]:
        out = trainer.predict(ScopeDataset(rows, tokenizer))
        return [ID2LABEL[int(i)] for i in np.argmax(out.predictions, axis=-1)]

    results: dict[str, Any] = {
        "model": f"{args.base_model} fine-tuned",
        "hyperparameters": {
            "epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size, "seed": args.seed,
        },
        "n_train": len(train_rows),
        "val": score("Validation (model selection)", val_rows, predict(val_rows)),
        "test": score("Held-out test", test_rows, predict(test_rows)),
    }
    if challenge_rows:
        results["challenge"] = score("Challenge set", challenge_rows, predict(challenge_rows))

    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Metrics -> {args.results}")

    save_path = args.out_dir / "final"
    save_path.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    print(f"Saved MiniLM classifier -> {save_path}")

    if args.push_to_hub:
        trainer.model.push_to_hub(args.push_to_hub)
        tokenizer.push_to_hub(args.push_to_hub)
        print(f"Pushed MiniLM classifier to Hub -> {args.push_to_hub}")


if __name__ == "__main__":
    torch.set_num_threads(max(1, torch.get_num_threads()))
    main()
