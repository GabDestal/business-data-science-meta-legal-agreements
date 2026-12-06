"""Fine-tune a MiniLM sequence classifier on scope_data.jsonl (280/60/60 split).

Usage:
    python -m src.classifier.train_minilm_classifier --push-to-hub your-hf-user/meta-scope-minilm
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from src.collect.sources import REPO_ROOT

DATA_PATH = REPO_ROOT / "data" / "eval" / "scope_data.jsonl"
DEFAULT_BASE_MODEL = "microsoft/MiniLM-L12-H384-uncased"
DEFAULT_OUT_DIR = REPO_ROOT / "models" / "minilm-scope-classifier"

CATEGORIES = [
    "1. Data collection",
    "2. Data use & sharing",
    "3. User rights & controls",
    "4. Content & account terms",
    "5. Out of scope",
]
LABEL2ID = {label: i for i, label in enumerate(CATEGORIES)}
ID2LABEL = {i: label for i, label in enumerate(CATEGORIES)}


class ScopeDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any, max_len: int = 128) -> None:
        self.encodings = tokenizer(
            [r["text"] for r in rows],
            truncation=True,
            padding=True,
            max_length=max_len,
        )
        self.labels = [LABEL2ID[r["label"]] for r in rows]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def load_split(path: Path, split: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                row = json.loads(line)
                if row.get("split") == split:
                    rows.append(row)
    return rows


def compute_metrics(eval_pred: Any) -> dict[str, float]:
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MiniLM on 5-category scope dataset.")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--push-to-hub", type=str, default="")
    args = parser.parse_args()

    train_rows = load_split(args.data, "train")
    val_rows = load_split(args.data, "val")
    test_rows = load_split(args.data, "test")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=len(CATEGORIES),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    train_ds = ScopeDataset(train_rows, tokenizer)
    val_ds = ScopeDataset(val_rows, tokenizer)
    test_ds = ScopeDataset(test_rows, tokenizer)

    training_args = TrainingArguments(
        output_dir=str(args.out_dir / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        logging_steps=10,
        report_to="none",
        save_total_limit=1,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )
    trainer.train()

    pred_out = trainer.predict(test_ds)
    test_preds = np.argmax(pred_out.predictions, axis=-1)
    test_true = [LABEL2ID[r["label"]] for r in test_rows]

    print("\n=== Held-out Test (MiniLM) ===")
    print(
        classification_report(
            test_true,
            test_preds,
            target_names=CATEGORIES,
            digits=4,
            zero_division=0,
        )
    )

    save_path = args.out_dir / "final"
    save_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_path)
    tokenizer.save_pretrained(save_path)
    print(f"Saved MiniLM classifier -> {save_path}")

    if args.push_to_hub:
        model.push_to_hub(args.push_to_hub)
        tokenizer.push_to_hub(args.push_to_hub)
        print(f"Pushed MiniLM classifier to Hub -> {args.push_to_hub}")


if __name__ == "__main__":
    main()