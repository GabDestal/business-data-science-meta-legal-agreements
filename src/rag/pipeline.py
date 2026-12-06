"""Two-step RAG + 5-class fallback pipeline for Meta legal & policy agreements.

1. Retrieve top-k sections from `data/processed/docs.jsonl`.
2. If top similarity >= `min_similarity`, generate a cited answer via OpenRouter.
3. Otherwise abstain and run the 5-category scope/intent classifier:
   - "5. Out of scope" -> polite out-of-scope rejection
   - Any of the 4 in-scope policy categories -> not in docs, route to human agent
"""
from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.collect.sources import REPO_ROOT

DOCS_PATH = REPO_ROOT / "data" / "processed" / "docs.jsonl"
CLASSIFIER_PATH = REPO_ROOT / "data" / "eval" / "scope_classifier.joblib"

OUT_OF_SCOPE_LABEL = "5. Out of scope"

SYSTEM_PROMPT = """You are an informational assistant explaining Meta's published legal and policy documents.
You provide general information only, NOT legal advice.

Rules:
1. Answer using ONLY the provided source passages.
2. Cite supporting passages inline using bracketed numbers like [1] or [1][2].
3. Every factual statement must be supported by at least one cited passage.
4. If the provided passages do not answer the question, state clearly that you could not find this in Meta's published documents. Do not guess or invent rules, URLs, or dates."""


@dataclass
class RetrievedChunk:
    rank: int
    score: float
    chunk_id: str
    doc_id: str
    title: str
    section: str
    url: str
    version_date: str
    text: str


class PolicyRAG:
    def __init__(
        self,
        docs_path: Path = DOCS_PATH,
        classifier_path: Path = CLASSIFIER_PATH,
        min_similarity: float = 0.12,
        openrouter_model: str | None = None,
    ) -> None:
        if not docs_path.is_file():
            raise FileNotFoundError(
                f"Missing {docs_path}. Run `python -m src.collect.parse` first."
            )
        self.docs = self._load_docs(docs_path)
        self.min_similarity = min_similarity
        self.openrouter_model = openrouter_model or os.getenv(
            "OPENROUTER_MODEL", "openrouter/free"
        )

        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        corpus = [
            f"{d.get('title', '')} | {d.get('section', '')} | {d.get('text', '')}"
            for d in self.docs
        ]
        self.matrix = self.vectorizer.fit_transform(corpus)

        self.classifier: Any = (
            joblib.load(classifier_path) if classifier_path.is_file() else None
        )

    @staticmethod
    def _load_docs(path: Path) -> list[dict]:
        rows: list[dict] = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        if len(self.docs) == 0 or top_k <= 0:
            return []
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix).ravel().astype(float)
        order = np.argsort(-scores)[:top_k]

        results: list[RetrievedChunk] = []
        for rank_idx, doc_idx in enumerate(order, start=1):
            d = self.docs[int(doc_idx)]
            results.append(
                RetrievedChunk(
                    rank=rank_idx,
                    score=float(scores[int(doc_idx)]),
                    chunk_id=d["id"],
                    doc_id=d["doc_id"],
                    title=d.get("title", d["doc_id"]),
                    section=d.get("section", ""),
                    url=d.get("url", ""),
                    version_date=d.get("last_revised") or d.get("version_date") or "N/A",
                    text=d.get("text", ""),
                )
            )
        return results

    def classify_fallback(self, query: str) -> dict[str, Any]:
        """Predict one of the 5 categories when retrieval confidence is below threshold."""
        if self.classifier is None:
            return {
                "category": "Unclassified (no fallback model loaded)",
                "in_scope": None,
                "routing": "human_agent_or_review",
            }

        pred = str(self.classifier.predict([query])[0])
        is_out_of_scope = pred.strip().lower().startswith("5.") or (
            pred.strip().lower() == OUT_OF_SCOPE_LABEL.lower()
        )
        return {
            "category": pred,
            "in_scope": not is_out_of_scope,
            "routing": "reject_out_of_scope" if is_out_of_scope else "route_to_human_agent",
        }

    @staticmethod
    def build_user_prompt(query: str, chunks: list[RetrievedChunk]) -> str:
        blocks = []
        for c in chunks:
            blocks.append(
                f"[{c.rank}] Document: {c.title} | Section: {c.section} | "
                f"URL: {c.url} | Revised: {c.version_date}\n{c.text[:1500]}"
            )
        return f"Question: {query}\n\nSource Passages:\n\n" + "\n\n---\n\n".join(blocks)

    def generate_answer(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        model: str | None = None,
    ) -> str:
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Set OPENROUTER_API_KEY in your environment or Hugging Face Space Secrets."
            )

        from openai import OpenAI

        client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
            default_headers={
                "HTTP-Referer": os.getenv("OPENROUTER_SITE_URL", "https://huggingface.co/spaces"),
                "X-Title": os.getenv("OPENROUTER_APP_NAME", "Meta Legal Policy RAG"),
            },
        )
        resp = client.chat.completions.create(
            model=model or self.openrouter_model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": self.build_user_prompt(query, chunks)},
            ],
        )
        return (resp.choices[0].message.content or "").strip()

    def ask(self, query: str, top_k: int = 5, model: str | None = None) -> dict[str, Any]:
        chunks = self.retrieve(query, top_k=top_k)
        top_score = chunks[0].score if chunks else 0.0

        sources = [
            {
                "rank": c.rank,
                "chunk_id": c.chunk_id,
                "title": c.title,
                "section": c.section,
                "url": c.url,
                "version_date": c.version_date,
                "score": round(c.score, 4),
            }
            for c in chunks
        ]

        if not chunks or top_score < self.min_similarity:
            fallback = self.classify_fallback(query)
            if not fallback["in_scope"] and fallback["category"] != "Unclassified (no fallback model loaded)":
                answer = (
                    "I can only answer questions about Meta's published terms and data practices, "
                    "and this request appears to be outside that scope."
                )
            else:
                answer = "I couldn't find this in Meta's published documents."

            return {
                "query": query,
                "abstained": True,
                "top_similarity": round(top_score, 4),
                "answer": answer,
                "fallback": fallback,
                "sources": sources if top_score >= self.min_similarity * 0.5 else [],
            }

        answer = self.generate_answer(query, chunks, model=model)
        return {
            "query": query,
            "abstained": False,
            "top_similarity": round(top_score, 4),
            "answer": answer,
            "fallback": None,
            "sources": sources,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Two-step Meta Legal RAG + 5-class fallback.")
    parser.add_argument("query", type=str)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-similarity", type=float, default=0.12)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--retrieve-only", action="store_true")
    args = parser.parse_args()

    rag = PolicyRAG(min_similarity=args.min_similarity, openrouter_model=args.model)
    if args.retrieve_only:
        for c in rag.retrieve(args.query, top_k=args.top_k):
            print(f"[{c.rank}] ({c.score:.4f}) {c.title} > {c.section} | {c.url}")
        return

    res = rag.ask(args.query, top_k=args.top_k, model=args.model)
    print("Abstained:", res["abstained"], "| Top sim:", res["top_similarity"])
    if res["fallback"]:
        print("Fallback:", res["fallback"])
    print("\nAnswer:\n" + res["answer"])
    if res["sources"]:
        print("\nSources:")
        for s in res["sources"]:
            print(
                f"  [{s['rank']}] {s['title']} — {s['section']} "
                f"(revised: {s['version_date']}) -> {s['url']}"
            )


if __name__ == "__main__":
    main()