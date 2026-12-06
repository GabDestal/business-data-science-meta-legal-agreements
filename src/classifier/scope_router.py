"""Inference wrapper for the fine-tuned MiniLM 5-category scope classifier."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_SCOPE_MODEL = os.getenv(
    "SCOPE_CLASSIFIER_MODEL",
    "microsoft/MiniLM-L6-H384-uncased",
)


class MiniLMScopeClassifier:
    def __init__(
        self,
        model_id_or_path: str | Path = DEFAULT_SCOPE_MODEL,
        device: str | None = None,
    ) -> None:
        self.model_id = str(model_id_or_path)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_id).to(
            self.device
        )
        self.model.eval()

    def classify(self, text: str) -> dict[str, Any]:
        cleaned = (text or "").strip()
        if not cleaned:
            return {"label": "5. Out of scope", "confidence": 0.0, "probs": {}}

        enc = self.tokenizer(
            cleaned,
            truncation=True,
            padding=True,
            max_length=128,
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