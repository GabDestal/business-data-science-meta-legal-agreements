"""Gradio UI for Meta Legal & Policy Retrieval + MiniLM Scope Fallback."""
from __future__ import annotations

import os
from pathlib import Path
import spaces
import gradio as gr

from src.collect.sources import REPO_ROOT
from src.rag.gemma_retriever import INDEX_PATH
from src.rag.pipeline import PolicyRAG

SCOPE_MODEL_ID = os.getenv(
    "SCOPE_CLASSIFIER_MODEL",
    str(REPO_ROOT / "models" / "minilm-scope-classifier" / "final"),
)

rag_pipeline = PolicyRAG(
    index_path=Path(os.getenv("GEMMA_INDEX_PATH", str(INDEX_PATH))),
    scope_model_id="georgerieh/meta-scope-minilm",
    min_similarity=float(os.getenv("MIN_SIMILARITY", "0.25")),
)


def format_chunks(chunks: list[dict]) -> str:
    if not chunks:
        return "No chunks retrieved."
    blocks: list[str] = []
    for i, c in enumerate(chunks, start=1):
        score = float(c.get("score", 0.0))
        doc_id = c.get("doc_id", "")
        section = c.get("section", "")
        url = c.get("url", "")
        text = (c.get("text", "") or "").strip()
        header = f"### [{i}] `{doc_id}` — {section} (similarity: `{score:.3f}`)"
        link_line = f"\nSource: {url}" if url else ""
        blocks.append(f"{header}\n\n{text}{link_line}")
    return "\n\n---\n\n".join(blocks)

@spaces.GPU(duration=30)
def handle_query(question: str, top_k: int, min_similarity: float, interpret_with_ai: bool, progress=gr.Progress()):
    if not question or not question.strip():
        yield "Please enter a question.", "", ""
        return

    progress(0.15, desc="Classifying scope and searching index...")
    yield "⏳ **Searching policy index & classifying scope...**", "", ""

    rag_pipeline.min_similarity = float(min_similarity)
    if interpret_with_ai:
        progress(0.65, desc="Generating AI summary...")

    result = rag_pipeline.ask(
        question.strip(),
        top_k=int(top_k),
        interpret_with_ai=bool(interpret_with_ai),
    )

    progress(1.0, desc="Done")
    mode_badge = (
        f"**Fallback / Abstain** | Scope: **{result['scope_label']}** "
        f"(`{result['scope_confidence']:.2f}`) | Top sim: `{result['top_similarity']:.3f}`"
        if result["fallback_used"]
        else f"**Matched Excerpts** | Scope: **{result['scope_label']}** "
        f"(`{result['scope_confidence']:.2f}`) | Top sim: `{result['top_similarity']:.3f}`"
    )
    yield mode_badge, result["summary"], format_chunks(result["chunks"])

with gr.Blocks(title="Meta Legal & Policy Lookup") as demo:
    gr.Markdown("# Meta Legal & Policy Excerpt Lookup & Scope Classifier")
    gr.Markdown(
        "Retrieves relevant policy passages using `google/embeddinggemma-2` over your precomputed index "
        "and classifies queries into 5 scope categories using a fine-tuned MiniLM classifier."
    )

    with gr.Row():
        question_in = gr.Textbox(
            label="Question or Topic",
            placeholder="e.g., Does Meta use information shared on its products to train generative AI models?",
            lines=2,
            scale=4,
        )
        with gr.Column(scale=1):
            top_k_in = gr.Slider(minimum=1, maximum=6, value=3, step=1, label="Top-K chunks")
            # top_k_in = 3
            sim_in = gr.Slider(
                minimum=0.0, maximum=1.0, value=0.25, step=0.01, label="Min similarity threshold"
            )
            # sim_in =0.25
            ai_interpretation = gr.Checkbox(label="Interpret with AI")

    ask_btn = gr.Button("Search & Classify", variant="primary")
    status_out = gr.Markdown(label="Status")
    summary_out = gr.Markdown(label="Summary")
    chunks_out = gr.Markdown(label="Matching Policy Passages")

    ask_btn.click(
        fn=handle_query,
        inputs=[question_in, top_k_in, sim_in, ai_interpretation],
        outputs=[status_out, summary_out, chunks_out],
    )
    question_in.submit(
        fn=handle_query,
        inputs=[question_in, top_k_in, sim_in, ai_interpretation],
        outputs=[status_out, summary_out, chunks_out],
    )

if __name__ == "__main__":
    demo.launch()