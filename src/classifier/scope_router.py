"""Inference wrapper for the fine-tuned MiniLM 5-category scope classifier."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.classifier.labels import OUT_OF_SCOPE
from src.collect.sources import REPO_ROOT

LOCAL_MODEL_DIR = REPO_ROOT / "models" / "minilm-scope-classifier" / "final"
HUB_MODEL_ID = "georgerieh/meta-scope-minilm"


def default_scope_model() -> str:
    """Env override > locally trained model > published Hub model.

    Never fall back to an un-fine-tuned base checkpoint: its classification head is
    random, so it would silently return meaningless labels.
    """
    if os.getenv("SCOPE_CLASSIFIER_MODEL"):
        return os.environ["SCOPE_CLASSIFIER_MODEL"]
    if (LOCAL_MODEL_DIR / "config.json").is_file():
        return str(LOCAL_MODEL_DIR)
    return HUB_MODEL_ID


class MiniLMScopeClassifier:
    def __init__(
        self,
        model_id_or_path: str | Path | None = None,
        device: str | None = None,
    ) -> None:
        self.model_id = str(model_id_or_path or default_scope_model())
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_id).to(
            self.device
        )
        self.model.eval()

    def classify(self, text: str) -> dict[str, Any]:
        cleaned = (text or "").strip()
        if not cleaned:
            return {"label": OUT_OF_SCOPE, "confidence": 0.0, "probs": {}}

        enc = self.tokenizer(
            cleaned,
            truncation=True,
            max_length=64,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**enc).logits
            probs_tensor = torch.softmax(logits, dim=-1).squeeze(0)

        id2label = self.model.config.id2label
        probs = {
            str(id2label[i]): float(probs_tensor[i].item())
            for i in range(len(probs_tensor))
        }
        best_idx = int(torch.argmax(probs_tensor).item())
        best_label = str(id2label[best_idx])
        best_conf = float(probs_tensor[best_idx].item())
        return {"label": best_label, "confidence": best_conf, "probs": probs}