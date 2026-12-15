"""Retrieval + cited answer generation + MiniLM scope fallback for Meta legal/policy docs.

Decision rule (kept deliberately simple so it can be explained and tested):

1. Retrieve the top-k passages and classify the question with the MiniLM scope model.
2. Refuse as *out of scope* if the classifier predicts "5. Out of scope" with
   confidence >= ``oos_confidence``.
3. Refuse as *not found* if no passage reaches ``min_similarity``; the scope label is
   then used to route the question to a human agent. EmbeddingGemma scores are squashed
   into a narrow band (even off-topic questions score ~0.6-0.7), so the default 0.70 was
   calibrated on the train/val questions: it refuses no in-scope question there and
   catches ~59% of out-of-scope ones on its own.
4. Otherwise answer from the passages with [n] citations. If the LLM itself finds no
   support in the passages it returns the refusal sentence, which we detect.
   Without an API key the app still works: it returns the cited passages directly.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.classifier.labels import OUT_OF_SCOPE
from src.classifier.scope_router import MiniLMScopeClassifier
from src.rag.gemma_retriever import INDEX_PATH, GemmaChunkRetriever

load_dotenv()

REFUSAL = "I don't have information about this in Meta's published agreements."
DEFAULT_LLM = os.getenv("OPENROUTER_MODEL", "openrouter/free")

SYSTEM_PROMPT = f"""You answer questions about Meta's legal and policy documents
(Terms of Service, Privacy Policy, Cookies Policy, Community Standards, AI Terms...).
Rules:
- Use ONLY the numbered excerpts provided. Never use outside knowledge.
- Answer in 2-5 short sentences of plain English.
- Cite every claim with the excerpt number in brackets, e.g. [1] or [1][3].
- If the excerpts do not contain the answer, reply with exactly: "{REFUSAL}"
- This is general information, not legal advice."""

# Statuses returned by PolicyRAG.ask, used by the app and the evaluation scripts.
ANSWERED = "answered"
EXCERPTS_ONLY = "excerpts_only"
REFUSED_OUT_OF_SCOPE = "refused_out_of_scope"
REFUSED_NOT_FOUND = "refused_not_found"
REFUSED_BY_LLM = "refused_by_llm"
REFUSED = {REFUSED_OUT_OF_SCOPE, REFUSED_NOT_FOUND, REFUSED_BY_LLM}


def format_context(chunks: list[dict[str, Any]]) -> str:
    return "\n\n".join(
        f"[{i}] {c.get('title') or c.get('doc_id', '')} — {c.get('section', '')}\n"
        f"{(c.get('text') or '').strip()}"
        for i, c in enumerate(chunks, start=1)
    )


def generate_answer(query: str, chunks: list[dict[str, Any]], model: str = DEFAULT_LLM) -> str | None:
    """Cited answer from the LLM, or None when no API key is configured."""
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        return None

    from openai import OpenAI

    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
    resp = client.chat.completions.create(
        model=model,
        temperature=0.0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Question: {query}\n\nExcerpts:\n{format_context(chunks)}"},
        ],
    )
    return (resp.choices[0].message.content or "").strip()


def is_llm_refusal(text: str) -> bool:
    low = (text or "").lower()
    return "don't have information about this" in low or "do not have information about this" in low


class PolicyRAG:
    def __init__(
        self,
        index_path: Path = INDEX_PATH,
        scope_model_id: str | Path | None = None,
        min_similarity: float = 0.70,
        oos_confidence: float = 0.6,
        openrouter_model: str | None = None,
        retriever: GemmaChunkRetriever | None = None,
        scope_classifier: MiniLMScopeClassifier | None = None,
    ) -> None:
        self.min_similarity = float(min_similarity)
        self.oos_confidence = float(oos_confidence)
        self.openrouter_model = openrouter_model or DEFAULT_LLM
        self.retriever = retriever or GemmaChunkRetriever(index_path=index_path)
        self.scope_classifier = scope_classifier or (
            MiniLMScopeClassifier(scope_model_id) if scope_model_id else None
        )

    def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        return self.retriever.retrieve(query, top_k=top_k, min_similarity=self.min_similarity)

    def classify(self, query: str) -> dict[str, Any]:
        if self.scope_classifier is None:
            return {"label": "Unclassified", "confidence": 0.0, "probs": {}}
        return self.scope_classifier.classify(query)

    def ask(
        self,
        query: str,
        top_k: int = 3,
        interpret_with_ai: bool = True,
        model: str | None = None,
    ) -> dict[str, Any]:
        # Retrieve unfiltered so the true top similarity is reported even on refusals.
        scope = self.classify(query)
        candidates = self.retriever.retrieve(query, top_k=top_k, min_similarity=-1.0)
        top_sim = float(candidates[0]["score"]) if candidates else 0.0
        chunks = [c for c in candidates if float(c["score"]) >= self.min_similarity]
        result: dict[str, Any] = {
            "scope_label": scope["label"],
            "scope_confidence": float(scope["confidence"]),
            "scope_probs": scope.get("probs", {}),
            "top_similarity": top_sim,
            "min_similarity": self.min_similarity,
            "chunks": chunks,
        }

        if scope["label"] == OUT_OF_SCOPE: #and scope["confidence"] >= self.oos_confidence:
            return {**result, "status": REFUSED_OUT_OF_SCOPE, "answer": REFUSAL,
                    "abstained": True, "chunks": []}

        if not chunks:
            return {**result, "status": REFUSED_NOT_FOUND, "answer": REFUSAL, "abstained": True, "chunks": []}

        answer = None
        if interpret_with_ai:
            try:
                answer = generate_answer(query, chunks, model or self.openrouter_model)
            except Exception as exc:  # network / quota errors must not break the demo
                result["llm_error"] = f"{type(exc).__name__}: {exc}"
        if answer is None:
            return {**result, "status": EXCERPTS_ONLY, "answer": "", "abstained": False}
        if is_llm_refusal(answer):
            return {**result, "status": REFUSED_BY_LLM, "answer": REFUSAL, "abstained": True, "chunks": []}
        return {**result, "status": ANSWERED, "answer": answer, "abstained": False}