"""Retrieval + MiniLM 5-category fallback pipeline for Meta legal/policy docs."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from dotenv import load_dotenv
from src.classifier.scope_router import MiniLMScopeClassifier
from src.rag.gemma_retriever import GemmaChunkRetriever, INDEX_PATH
load_dotenv()
INTERPRET_SYSTEM_PROMPT = """You interpret Meta legal and policy excerpts for users.
Use ONLY the provided policy chunks and scope classification.
- Explain the rules clearly and concisely in plain language.
- Cite every claim using bracketed chunk numbers like [1] or [1][2].
- If the retrieved passages are low-similarity or do not answer the question, say so clearly instead of guessing."""


def interpret_with_llm(
    query: str,
    chunks: list[dict[str, Any]],
    scope_label: str,
    model: str = "openrouter/free",
) -> str:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        return "LLM interpretation unavailable: set `OPENROUTER_API_KEY` to enable."

    from openai import OpenAI

    context = "\n\n".join(
        f"[{i}] ({c.get('doc_id', '')} | {c.get('section', '')}): {(c.get('text') or '').strip()}"
        for i, c in enumerate(chunks, start=1)
    )
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )
    resp = client.chat.completions.create(
        model=model,
        temperature=0.0,
        messages=[
            {"role": "system", "content": INTERPRET_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Scope classification: {scope_label}\n"
                    f"Question: {query}\n\n"
                    f"Retrieved excerpts:\n{context}"
                ),
            },
        ],
    )
    return (resp.choices[0].message.content or "").strip()

class PolicyRAG:
    def __init__(
        self,
        index_path: Path = INDEX_PATH,
        scope_model_id: str | Path | None = None,
        min_similarity: float = 0.25,
        retriever: GemmaChunkRetriever | None = None,
        scope_classifier: MiniLMScopeClassifier | None = None,
    ) -> None:
        self.min_similarity = float(min_similarity)
        self.retriever = retriever or GemmaChunkRetriever(index_path=index_path)
        self.scope_classifier = scope_classifier or (
            MiniLMScopeClassifier(scope_model_id) if scope_model_id else None
        )

    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        return self.retriever.retrieve(query, top_k=top_k, min_similarity=self.min_similarity)

    def ask(self, query: str, top_k: int = 3, interpret_with_ai=True) -> dict[str, Any]:
        chunks = self.retrieve(query, top_k=top_k)
        top_sim = float(chunks[0]["score"]) if chunks else 0.0

        scope_info = (
            self.scope_classifier.classify(query)
            if self.scope_classifier is not None
            else {"label": "Unclassified", "confidence": 0.0, "probs": {}}
        )
        label = scope_info["label"]
        conf = scope_info["confidence"]
        if label == "5. Out of scope":
                        summary = (
                            f"Outside the scope of Meta's published legal and policy documents "
                            f"(**{label}**, confidence `{conf:.2f}`). "
                            f"Top retrieval similarity was `{top_sim:.3f}` (threshold: `{self.min_similarity:.3f}`)."
                        )
                        return {
                            "summary": summary,
                            "abstained": True,
                            "fallback_used": True,
                            "scope_label": label,
                            "scope_confidence": conf,
                            "scope_probs": scope_info.get("probs", {}),
                            "top_similarity": top_sim,
                            "chunks": [],
                        }
        elif not chunks or top_sim < self.min_similarity:
            summary = (
                f"No high-confidence policy match found (top similarity `{top_sim:.3f}` < "
                f"`{self.min_similarity:.3f}`). Routed to **{label}** (confidence `{conf:.2f}`) "
                f"for targeted review."
            )

            return {
                "summary": summary,
                "abstained": True,
                "fallback_used": True,
                "scope_label": label,
                "scope_confidence": conf,
                "scope_probs": scope_info.get("probs", {}),
                "top_similarity": top_sim,
                "chunks": chunks,
            }
        else: 
            str1=f"Found **{len(chunks)}** matching policy passage(s)"
            str2 = ""
                # f"(top similarity: `{top_sim:.3f}` | scope triage: **{label}**, `{conf:.2f}`)."
            if interpret_with_ai:
                str2 = interpret_with_llm(query, chunks, label)
            summary = str1+"\n"+str2
            return {
                "summary": summary,
                "abstained": False,
                "fallback_used": False,
                "scope_label": label,
                "scope_confidence": conf,
                "scope_probs": scope_info.get("probs", {}),
                "top_similarity": top_sim,
                "chunks": chunks,
            }
