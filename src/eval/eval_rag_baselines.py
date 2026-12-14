"""Evaluate PolicyRAG against Base Model and Plain Prompt baselines.

Modes compared:
  1. rag: retrieval + abstention/fallback + cited generation
  2. base_model: same system prompt/rules, no retrieval
  3. plain_prompt: raw question only, no system prompt, no retrieval

Usage:
    python -m src.eval.eval_rag_baselines --dataset data/eval/rag_20_test.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any
import tqdm

from src.collect.sources import REPO_ROOT
from src.rag.pipeline import PolicyRAG, SYSTEM_PROMPT

DEFAULT_TEST_PATH = REPO_ROOT / "src" / "eval" / "rag_20_test.jsonl"
DEFAULT_OUT_PATH = REPO_ROOT / "data" / "eval" / "rag_baseline_results.jsonl"

ABSTAIN_PATTERNS = [
    r"couldn't find this in meta's published documents",
    r"could not find this in meta's published documents",
    r"not in meta's published documents",
    r"do not contain enough information",
    r"can only answer questions about meta's",
    r"outside that scope",
    r"don.t have information about this in meta.s published agreements",
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing dataset file: {path}")
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def is_abstention(text: str, rag_abstained: bool = False) -> bool:
    if rag_abstained:
        return True
    low = (text or "").lower()
    return any(re.search(pat, low) for pat in ABSTAIN_PATTERNS)


def has_inline_citation(text: str) -> bool:
    return bool(re.search(r"\[\d+\]", text or ""))


def call_openrouter(
    messages: list[dict[str, str]],
    model: str,
    temperature: float = 0.0,
) -> str:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENROUTER_API_KEY before running baseline evaluation.")

    from openai import OpenAI

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        default_headers={
            "HTTP-Referer": os.getenv("OPENROUTER_SITE_URL", "https://huggingface.co/spaces"),
            "X-Title": os.getenv("OPENROUTER_APP_NAME", "Meta Legal Policy RAG Eval"),
        },
    )
    resp = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=messages,
    )
    return (resp.choices[0].message.content or "").strip()


def _chunk_field(chunk: Any, *names: str) -> str:
    for name in names:
        if isinstance(chunk, dict) and chunk.get(name):
            return str(chunk[name])
        if hasattr(chunk, name) and getattr(chunk, name):
            return str(getattr(chunk, name))
    return ""


def retrieval_hit(chunks: list[Any], item: dict[str, Any]) -> bool | None:
    if not item.get("answerable", True):
        return None

    exp_chunk_ids = [
        str(cid).strip().lower()
        for cid in (item.get("expected_chunk_ids") or [])
        if str(cid).strip()
    ]
    exp_doc = str(item.get("doc_id") or item.get("expected_doc_id") or "").strip().lower()
    exp_sec = str(
        item.get("expected_section") or item.get("expected_section_substring") or ""
    ).strip().lower()

    if not exp_chunk_ids and not exp_doc and not exp_sec:
        return None

    for c in chunks:
        cid = _chunk_field(c, "chunk_id", "id").lower()
        doc_id = _chunk_field(c, "doc_id", "label_doc_id").lower()
        section = _chunk_field(c, "section").lower()

        if exp_chunk_ids and cid and cid in exp_chunk_ids:
            return True

        doc_ok = (not exp_doc) or (exp_doc in doc_id) or (exp_doc in cid)
        sec_ok = (not exp_sec) or (exp_sec in section)
        if (exp_doc or exp_sec) and doc_ok and sec_ok:
            return True

    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAG vs Base Model vs Plain Prompt eval.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_TEST_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--min-similarity", type=float, default=0.70)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--sleep", type=float, default=0.5, help="Pause between API calls")
    args = parser.parse_args()

    items = load_jsonl(args.dataset)
    rag = PolicyRAG(min_similarity=args.min_similarity, openrouter_model=args.model)
    model_name = args.model or rag.openrouter_model

    records: list[dict[str, Any]] = []
    for item in tqdm.tqdm(items):
        q = item["question"]
        answerable = bool(item.get("answerable", True))
        qid = item.get("query_id") or item.get("id", "")

        # 1. RAG system
        chunks = rag.retrieve(q, top_k=args.top_k)
        hit = retrieval_hit(chunks, item)
        rag_res = rag.ask(q, top_k=args.top_k, model=model_name)
        rag_ans = rag_res["answer"]
        rag_abstain = is_abstention(rag_ans, rag_abstained=bool(rag_res.get("abstained")))
        time.sleep(args.sleep)

        # 2. Base model (same system prompt, no retrieval)
        base_ans = call_openrouter(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": q},
            ],
            model=model_name,
        )
        base_abstain = is_abstention(base_ans, rag_abstained=False)
        time.sleep(args.sleep)

        # 3. Plain prompt (no system prompt, no retrieval)
        plain_ans = call_openrouter(
            [{"role": "user", "content": q}],
            model=model_name,
        )
        plain_abstain = is_abstention(plain_ans, rag_abstained=False)
        time.sleep(args.sleep)

        records.append(
            {
                "query_id": qid,
                "answerable": answerable,
                "question": q,
                "doc_id": item.get("doc_id", ""),
                "expected_section": item.get("expected_section", ""),
                "expected_chunk_ids": item.get("expected_chunk_ids", []),
                "url": item.get("url", ""),
                "reference_answer": item.get("reference_answer", ""),
                "reference_excerpt": item.get("reference_excerpt", ""),
                "retrieval_hit": hit,
                "top_similarity": rag_res.get("top_similarity"),
                "rag_answer": rag_ans,
                "rag_abstained": rag_abstain,
                "rag_has_citation": has_inline_citation(rag_ans),
                "base_answer": base_ans,
                "base_abstained": base_abstain,
                "plain_answer": plain_ans,
                "plain_abstained": plain_abstain,
                # Human grading columns (0 / 1 / 2) for two graders
                "grader1_correctness_0_1_2": None,
                "grader2_correctness_0_1_2": None,
                "citation_supported_bool": None,
            }
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    ans_items = [r for r in records if r["answerable"]]
    unans_items = [r for r in records if not r["answerable"]]
    hits = [r["retrieval_hit"] for r in ans_items if r["retrieval_hit"] is not None]

    print(
        f"\n=== Summary (n={len(records)}: {len(ans_items)} answerable, "
        f"{len(unans_items)} unanswerable) ==="
    )
    if hits:
        print(f"Retrieval hit rate (answerable): {sum(1 for h in hits if h) / len(hits):.4f}")
    if ans_items:
        answered_rag = [r for r in ans_items if not r["rag_abstained"]]
        cite_rate = (
            sum(1 for r in answered_rag if r["rag_has_citation"]) / len(answered_rag)
            if answered_rag
            else 0.0
        )
        print(f"RAG inline citation rate (on answered): {cite_rate:.4f}")
    if unans_items:
        print(
            "Correct abstention rate (unanswerable) | "
            f"RAG: {sum(1 for r in unans_items if r['rag_abstained']) / len(unans_items):.4f} | "
            f"Base: {sum(1 for r in unans_items if r['base_abstained']) / len(unans_items):.4f} | "
            f"Plain: {sum(1 for r in unans_items if r['plain_abstained']) / len(unans_items):.4f}"
        )
    print(f"Saved detailed results & grading sheet -> {args.out}")


if __name__ == "__main__":
    main()