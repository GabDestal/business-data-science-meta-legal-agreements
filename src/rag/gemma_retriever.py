"""Chunk retriever backed by google/embeddinggemma-2 with cached embeddings.

Usage:
    python -m src.rag.gemma_retriever --build-index
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from src.collect.sources import REPO_ROOT

DOCS_PATH = REPO_ROOT / "data" / "processed" / "docs.jsonl"
INDEX_PATH = REPO_ROOT / "data" / "processed" / "gemma2_chunk_index.npz"
GEMMA_EMBED_MODEL = "google/embeddinggemma-2"


def _pool_and_normalize(outputs: Any, attention_mask: torch.Tensor) -> np.ndarray:
    """Mean-pool token embeddings and L2-normalize for cosine similarity."""
    if hasattr(outputs, "pooler_output") and outputs.pooler_output is not None:
        emb = outputs.pooler_output
    else:
        token_emb = outputs.last_hidden_state
        mask = attention_mask.unsqueeze(-1).expand(token_emb.size()).float()
        summed = torch.sum(token_emb * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)
        emb = summed / counts
    emb = torch.nn.functional.normalize(emb.float(), p=2, dim=-1)
    return emb.cpu().numpy()


class GemmaChunkRetriever:
    def __init__(
        self,
        model_name: str = GEMMA_EMBED_MODEL,
        index_path: Path = INDEX_PATH,
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.index_path = index_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

        self.doc_embeddings: np.ndarray | None = None
        self.chunks: list[dict[str, Any]] = []
        if self.index_path.is_file():
            self.load_index()

    def encode(self, texts: list[str], batch_size: int = 16, max_length: int = 512) -> np.ndarray:
        all_vecs: list[np.ndarray] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                out = self.model(**enc)
            all_vecs.append(_pool_and_normalize(out, enc["attention_mask"]))
        return np.vstack(all_vecs) if all_vecs else np.zeros((0, 1), dtype=np.float32)

    def build_and_save_index(self, docs_path: Path = DOCS_PATH) -> None:
        chunks: list[dict[str, Any]] = []
        with open(docs_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    chunks.append(json.loads(line))

        passages = [
            f"{c.get('title', '')} | {c.get('section', '')} | {c.get('text', '')}"
            for c in chunks
        ]
        vecs = self.encode(passages, batch_size=16)
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            self.index_path,
            embeddings=vecs,
            chunks_json=json.dumps(chunks, ensure_ascii=False),
        )
        self.doc_embeddings = vecs
        self.chunks = chunks
        print(f"Indexed {len(chunks)} chunks with {self.model_name} -> {self.index_path}")

    def load_index(self) -> None:
        data = np.load(self.index_path, allow_pickle=False)
        self.doc_embeddings = data["embeddings"]
        self.chunks = json.loads(str(data["chunks_json"]))

    def retrieve(self, query: str, top_k: int = 3, min_similarity: float = 0.25) -> list[dict[str, Any]]:
        if self.doc_embeddings is None or not self.chunks:
            raise RuntimeError(f"Chunk index not found at {self.index_path}. Build it first.")
        q_vec = self.encode([query], batch_size=1)[0]
        scores = self.doc_embeddings @ q_vec
        top_idx = np.argsort(-scores)[:top_k]
        results: list[dict[str, Any]] = []
        for rank, idx in enumerate(top_idx, start=1):
            item = dict(self.chunks[int(idx)])
            item["rank"] = rank
            item["score"] = float(scores[int(idx)])
            if float(scores[int(idx)]) > min_similarity:
                results.append(item)
        return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Build/query EmbeddingGemma-2 chunk index.")
    parser.add_argument("--build-index", action="store_true")
    parser.add_argument("--docs", type=Path, default=DOCS_PATH)
    parser.add_argument("--query", type=str, default="")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    retriever = GemmaChunkRetriever()
    if args.build_index:
        retriever.build_and_save_index(args.docs)
    if args.query:
        for hit in retriever.retrieve(args.query, top_k=args.top_k):
            print(f"[{hit['rank']}] sim={hit['score']:.4f} | {hit.get('doc_id')} | {hit.get('section')}")


if __name__ == "__main__":
    main()