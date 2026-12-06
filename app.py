"""Gradio UI for Meta Legal & Policy RAG Assistant (`app.py`)."""
from __future__ import annotations

import os
import gradio as gr

from src.rag.pipeline import PolicyRAG

rag = PolicyRAG(
    min_similarity=float(os.getenv("MIN_SIMILARITY", "0.12")),
    openrouter_model=os.getenv("OPENROUTER_MODEL", "openrouter/free"),
)


def _format_sources(sources: list[dict]) -> str:
    if not sources:
        return ""
    lines = ["\n\n---\n**Sources**"]
    for s in sources:
        title = s.get("title", "Meta Policy Document")
        section = s.get("section") or "General"
        url = s.get("url") or ""
        rev = s.get("version_date") or "N/A"
        score = s.get("score", 0.0)
        link_md = f"[{title} — {section}]({url})" if url else f"**{title}** — {section}"
        lines.append(f"- **[{s['rank']}]** {link_md} *(revised: {rev}, sim: {score:.3f})*")
    return "\n".join(lines)


def _format_fallback(fallback: dict | None) -> str:
    if not fallback:
        return ""
    category = fallback.get("category", "Unknown")
    in_scope = fallback.get("in_scope")
    routing = fallback.get("routing", "")
    scope_str = "Yes" if in_scope is True else ("No" if in_scope is False else "Unknown")
    return (
        f"\n\n---\n**Triage / Fallback**\n"
        f"- **In scope:** {scope_str}\n"
        f"- **Category:** {category}\n"
        f"- **Action:** `{routing}`"
    )


def chat_fn(message: str, history: list, top_k: int) -> str:
    query = (message or "").strip()
    if not query:
        return "Please enter a question about Meta's published legal agreements or privacy policies."

    try:
        result = rag.ask(query, top_k=int(top_k))
    except Exception as exc:
        err_text = str(exc)
        if "429" in err_text or "rate limit" in err_text.lower():
            return (
                "The free OpenRouter model endpoint is currently rate-limited. "
                "Please wait a moment and try again."
            )
        return f"Unable to generate a response right now: {err_text}"

    answer = result.get("answer", "")
    if result.get("abstained"):
        return f"{answer}{_format_fallback(result.get('fallback'))}"

    return f"{answer}{_format_sources(result.get('sources', []))}"


LEGAL_DISCLAIMER = (
    "> **Disclaimer:** This assistant provides general informational summaries of Meta's "
    "published legal and policy documents only—**not legal advice**. Answers are generated "
    "strictly from retrieved passages and may be incomplete or out of date."
)

demo = gr.ChatInterface(
    fn=chat_fn,
    title="Meta Legal & Policy RAG Assistant",
    description=(
        "Ask questions about Meta's Terms of Service, Privacy Policy, Cookies Policy, "
        "and related agreements.\n\n" + LEGAL_DISCLAIMER
    ),
    additional_inputs=[
        gr.Slider(minimum=1, maximum=6, value=3, step=1, label="Top-K Passages"),
    ],
    examples=[
        ["Is my data used to train Meta's AI?", 3],
        ["How does Meta use cookies?", 3],
        ["Do you have a PDF version of the Terms of Service?", 3],
        ["Can you write me a small Python script?", 3],
    ],
)

if __name__ == "__main__":
    demo.launch()