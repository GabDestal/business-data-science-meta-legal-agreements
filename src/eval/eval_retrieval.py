"""Evaluate retrieval Recall@k and MRR@k on data/eval/rag_test.jsonl
with unrouted retrieval vs. soft domain-boosted retrieval.

Instead of hard-filtering out non-routed domains, chunks in predicted
domains receive a configurable score boost over full-corpus candidates.

Usage:
    python -m src.eval.eval_retrieval --top-k 5 --min-confidence 0.30 --domain-boost 0.15
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.collect.sources import REPO_ROOT
from src.eval.build_eval_sets import infer_domain

DOCS_PATH = REPO_ROOT / "data" / "processed" / "docs.jsonl"
RAG_TEST_PATH = REPO_ROOT / "data" / "eval" / "rag_test.jsonl"
MODEL_PATH = REPO_ROOT / "data" / "eval" / "domain_classifier.joblib"


def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required file: {path}")
    rows: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def enrich_docs_with_domain(docs: list[dict]) -> list[dict]:
    enriched: list[dict] = []
    for d in docs:
        row = dict(d)
        row["domain"] = infer_domain(row.get("doc_id", ""), row.get("title", ""))
        row["search_text"] = (
            f"{row.get('title', '')} | {row.get('section', '')} | {row.get('text', '')}"
        )
        enriched.append(row)
    return enriched


class TfidfChunkRetriever:
    """Baseline TF-IDF retriever supporting optional soft domain score boosts."""

    def __init__(self, docs: list[dict]) -> None:
        self.docs = docs
        self.id_to_idx = {d["id"]: i for i, d in enumerate(docs)}
        self.doc_domains = np.array([d["domain"] for d in docs], dtype=object)

        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        corpus = [d["search_text"] for d in docs]
        self.matrix = self.vectorizer.fit_transform(corpus) if corpus else None

    def rank(
        self,
        query: str,
        top_k: int = 5,
        domain_boosts: dict[str, float] | None = None,
    ) -> list[str]:
        if self.matrix is None or len(self.docs) == 0 or top_k <= 0:
            return []

        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(q_vec, self.matrix).ravel().astype(float)

        if domain_boosts:
            for dom, bonus in domain_boosts.items():
                if bonus != 0.0:
                    scores = np.where(self.doc_domains == dom, scores + bonus, scores)

        order = np.argsort(-scores)[:top_k]
        return [self.docs[i]["id"] for i in order]


def _score_matrix(clf: Any, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return (classes, probability_or_pseudo_prob_matrix) of shape (n_texts, n_classes)."""
    classes = np.asarray(clf.classes_)
    if hasattr(clf, "predict_proba"):
        probs = np.asarray(clf.predict_proba(texts), dtype=float)
        return classes, probs

    if hasattr(clf, "decision_function"):
        margins = np.asarray(clf.decision_function(texts), dtype=float)
        if margins.ndim == 1:
            p_pos = 1.0 / (1.0 + np.exp(-margins))
            probs = np.column_stack([1.0 - p_pos, p_pos])
        else:
            shifted = margins - np.max(margins, axis=1, keepdims=True)
            exp_m = np.exp(shifted)
            probs = exp_m / np.sum(exp_m, axis=1, keepdims=True)
        return classes, probs

    preds = clf.predict(texts)
    probs = np.zeros((len(texts), len(classes)), dtype=float)
    class_to_col = {c: idx for idx, c in enumerate(classes)}
    for row_idx, p in enumerate(preds):
        if p in class_to_col:
            probs[row_idx, class_to_col[p]] = 1.0
    return classes, probs


def build_domain_boosts(
    classes: np.ndarray,
    row_scores: np.ndarray,
    min_confidence: float,
    boost: float,
) -> tuple[dict[str, float], list[str], float, bool]:
    """Build per-domain score boosts for top-1 (and optionally top-2) domains."""
    order = np.argsort(-row_scores)
    top1_idx = int(order[0])
    top1_dom = str(classes[top1_idx])
    top1_conf = float(row_scores[top1_idx])

    boosts: dict[str, float] = {top1_dom: boost}
    selected = [top1_dom]
    used_top2 = False

    if top1_conf < min_confidence and len(order) > 1:
        top2_idx = int(order[1])
        top2_dom = str(classes[top2_idx])
        if top2_dom != top1_dom:
            boosts[top2_dom] = 0.5 * boost
            selected.append(top2_dom)
            used_top2 = True

    return boosts, selected, top1_conf, used_top2


def recall_at_k(ranked_ids: list[str], expected_ids: set[str], k: int) -> float:
    if not expected_ids:
        return 0.0
    top_hits = set(ranked_ids[:k])
    return 1.0 if (top_hits & expected_ids) else 0.0


def mrr_at_k(ranked_ids: list[str], expected_ids: set[str], k: int) -> float:
    if not expected_ids:
        return 0.0
    for rank, chunk_id in enumerate(ranked_ids[:k], start=1):
        if chunk_id in expected_ids:
            return 1.0 / rank
    return 0.0


def evaluate_mode(
    mode_name: str,
    test_items: list[dict],
    retrieve_fn: Callable[[dict], list[str]],
    k: int,
) -> dict[str, float]:
    recalls: list[float] = []
    mrrs: list[float] = []
    top1_domain_matches: list[float] = []
    expanded_count = 0

    for item in test_items:
        expected_ids = set(item.get("expected_chunk_ids", []))
        if not expected_ids:
            continue
        ranked_ids = retrieve_fn(item)
        recalls.append(recall_at_k(ranked_ids, expected_ids, k))
        mrrs.append(mrr_at_k(ranked_ids, expected_ids, k))

        pred_dom = item.get("_top1_domain")
        true_dom = infer_domain(item.get("doc_id", ""), item.get("title", ""))
        if pred_dom is not None:
            top1_domain_matches.append(1.0 if pred_dom == true_dom else 0.0)
        if item.get("_used_top2"):
            expanded_count += 1

    n = len(recalls)
    summary = {
        "n_queries": float(n),
        f"recall@{k}": sum(recalls) / max(n, 1),
        f"mrr@{k}": sum(mrrs) / max(n, 1),
    }
    if top1_domain_matches:
        summary["top1_route_acc"] = sum(top1_domain_matches) / max(n, 1)
    print(
        f"[{mode_name}] n={n} | Recall@{k}={summary[f'recall@{k}']:.4f} | "
        f"MRR@{k}={summary[f'mrr@{k}']:.4f}"
        + (
            f" | Top1Acc={summary['top1_route_acc']:.4f} | Top2Expanded={expanded_count}/{n}"
            if "top1_route_acc" in summary
            else ""
        )
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate RAG retrieval with unrouted vs. soft domain-boosted scoring."
    )
    parser.add_argument("--top-k", type=int, default=5, help="Cutoff k for Recall@k and MRR@k")
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.30,
        help="Include top-2 domain boost when top-1 confidence is below this threshold",
    )
    parser.add_argument(
        "--domain-boost",
        type=float,
        default=0.15,
        help="Additive score boost for top-1 predicted domain (top-2 gets half)",
    )
    args = parser.parse_args()

    docs = enrich_docs_with_domain(load_jsonl(DOCS_PATH))
    test_items = load_jsonl(RAG_TEST_PATH)
    retriever = TfidfChunkRetriever(docs)

    # 1. Unrouted baseline (no domain boost)
    evaluate_mode(
        "unrouted",
        test_items,
        lambda item: retriever.rank(item["question"], top_k=args.top_k, domain_boosts=None),
        k=args.top_k,
    )

    # 2. Soft domain-boosted retrieval
    if not MODEL_PATH.is_file():
        print(f"\nClassifier not found at {MODEL_PATH}; skipping soft-boosted evaluation.")
        return

    clf = joblib.load(MODEL_PATH)
    questions = [item["question"] for item in test_items]
    classes, score_matrix = (
        _score_matrix(clf, questions) if questions else (np.array([]), np.zeros((0, 0)))
    )

    boosted_items: list[dict] = []
    for idx, item in enumerate(test_items):
        copied = dict(item)
        if len(classes) > 0:
            boosts, selected_doms, top1_conf, used_top2 = build_domain_boosts(
                classes,
                score_matrix[idx],
                min_confidence=args.min_confidence,
                boost=args.domain_boost,
            )
            copied["_domain_boosts"] = boosts
            copied["_routed_domains"] = selected_doms
            copied["_top1_domain"] = selected_doms[0]
            copied["_top1_conf"] = top1_conf
            copied["_used_top2"] = used_top2
        else:
            copied["_domain_boosts"] = {}
            copied["_routed_domains"] = []
            copied["_top1_domain"] = None
            copied["_top1_conf"] = 0.0
            copied["_used_top2"] = False
        boosted_items.append(copied)

    def boosted_retrieve(item: dict) -> list[str]:
        return retriever.rank(
            item["question"],
            top_k=args.top_k,
            domain_boosts=item["_domain_boosts"],
        )

    mode_label = (
        f"soft_boost(b={args.domain_boost:.2f},top2<{args.min_confidence:.2f})"
    )
    evaluate_mode(mode_label, boosted_items, boosted_retrieve, k=args.top_k)


if __name__ == "__main__":
    main()