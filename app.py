"""Gradio app: answers questions about Meta's legal agreements, with citations,
and refuses (then routes to a topic) when the answer is not in the documents."""
from __future__ import annotations

import html
import os
from pathlib import Path

import gradio as gr

from src.classifier.labels import CATEGORIES, DEFINITIONS, OUT_OF_SCOPE
from src.rag.gemma_retriever import INDEX_PATH
from src.rag.pipeline import (
    ANSWERED,
    EXCERPTS_ONLY,
    REFUSAL,
    REFUSED_BY_LLM,
    REFUSED_NOT_FOUND,
    REFUSED_OUT_OF_SCOPE,
    PolicyRAG,
)

try:  # ZeroGPU decorator on Hugging Face Spaces; a no-op everywhere else.
    import spaces

    gpu = spaces.GPU(duration=30)
except ImportError:
    def gpu(fn):
        return fn

DEFAULT_TOP_K = int(os.getenv("TOP_K", "3"))
DEFAULT_MIN_SIM = float(os.getenv("MIN_SIMILARITY", "0.70"))
DEFAULT_OOS_CONF = float(os.getenv("OOS_CONFIDENCE", "0.6"))
HAS_LLM = bool(os.getenv("OPENROUTER_API_KEY"))
REPO_URL = "https://github.com/GabDestal/business-data-science-meta-legal-agreements"

rag = PolicyRAG(
    index_path=Path(os.getenv("GEMMA_INDEX_PATH", str(INDEX_PATH))),
    scope_model_id=os.getenv("SCOPE_CLASSIFIER_MODEL") or None,  # None -> local model, else Hub
    min_similarity=DEFAULT_MIN_SIM,
    oos_confidence=DEFAULT_OOS_CONF,
)
if rag.scope_classifier is None:
    from src.classifier.scope_router import MiniLMScopeClassifier

    rag.scope_classifier = MiniLMScopeClassifier()

EXAMPLES = [
    "Does Meta use my public posts to train its AI models?",
    "Who owns the photos I upload to Instagram?",
    "How can I download a copy of my Facebook data?",
    "Can Meta disable my account without warning?",
    "What is the exact monthly price of the ad-free subscription in euros?",
    "What's a good recipe for sourdough bread?",
]

STATUS = {
    ANSWERED: ("ok", "Answered from Meta's documents"),
    EXCERPTS_ONLY: ("ok", "Most relevant passages"),
    REFUSED_NOT_FOUND: ("warn", "Not found in Meta's documents"),
    REFUSED_BY_LLM: ("warn", "Not found in Meta's documents"),
    REFUSED_OUT_OF_SCOPE: ("off", "Outside this assistant's scope"),
}

CSS = """
.status-card {border-left: 6px solid var(--color-accent); border-radius: 8px;
  padding: 14px 18px; background: var(--block-background-fill);}
.status-card.ok   {border-left-color: #16a34a;}
.status-card.warn {border-left-color: #d97706;}
.status-card.off  {border-left-color: #6b7280;}
.status-title {font-weight: 600; font-size: 0.85rem; text-transform: uppercase;
  letter-spacing: .04em; opacity: .75; margin-bottom: 6px;}
.status-body {font-size: 1.05rem; line-height: 1.55;}
.source {margin: 6px 0;}
.source summary {cursor: pointer;}
.source .meta {opacity: .7; font-size: .85rem;}
.source blockquote {margin: 8px 0 4px; white-space: pre-wrap;}
footer {visibility: hidden;}
"""


def _card(kind: str, title: str, body_md: str) -> str:
    # The body is passed through markdown by gr.Markdown; we only wrap it.
    return (
        f'<div class="status-card {kind}"><div class="status-title">{html.escape(title)}</div>'
        f'<div class="status-body">\n\n{body_md}\n\n</div></div>'
    )


def render_sources(chunks: list[dict]) -> str:
    if not chunks:
        return "_No passages shown._"
    blocks = []
    for i, c in enumerate(chunks, start=1):
        title = html.escape(c.get("title") or c.get("doc_id", ""))
        section = html.escape(c.get("section", ""))
        url = c.get("url", "")
        link = f' · <a href="{html.escape(url)}" target="_blank">open on Meta’s site ↗</a>' if url else ""
        text = html.escape((c.get("text") or "").strip())
        if len(text) > 1200:
            text = text[:1200].rsplit(" ", 1)[0] + " …"
        blocks.append(
            f'<details class="source" {"open" if i == 1 else ""}><summary><b>[{i}] {title}</b> — {section}'
            f'<span class="meta"> · similarity {float(c.get("score", 0)):.2f}{link}</span></summary>'
            f"<blockquote>{text}</blockquote></details>"
        )
    return "\n".join(blocks)


def render_answer(res: dict) -> str:
    kind, title = STATUS[res["status"]]
    label = res["scope_label"]
    if res["status"] == ANSWERED:
        body = res["answer"] + "\n\n<small>General information from Meta’s published documents — not legal advice.</small>"
    elif res["status"] == EXCERPTS_ONLY:
        why = "AI summary is turned off" if not res.get("llm_error") else "the AI summary service is unavailable right now"
        body = f"Here are the passages that best match your question ({why}). Numbers refer to the sources below."
    elif res["status"] == REFUSED_OUT_OF_SCOPE:
        body = (
            f"{REFUSAL}\n\nThis assistant only covers Meta’s Terms of Service, Privacy and Cookies "
            "policies, Community Standards and related legal pages."
        )
    else:
        route = (
            f"\n\nRouted to a human agent for: **{label}**."
            if label in CATEGORIES and label != OUT_OF_SCOPE
            else ""
        )
        body = f"{REFUSAL}{route}"
    return _card(kind, title, body)


def render_diagnostics(res: dict) -> str:
    return (
        f"Top passage similarity: **{res['top_similarity']:.2f}** "
        f"(answer threshold {res['min_similarity']:.2f})  \n"
        f"Predicted topic: **{res['scope_label']}** ({res['scope_confidence']:.0%})"
    )


@gpu
def answer(question: str, top_k: int, min_sim: float, oos_conf: float, use_llm: bool):
    question = (question or "").strip()
    if not question:
        return _card("off", "Ask a question", "Type a question about Meta's terms or policies."), "", {}, ""
    rag.min_similarity = float(min_sim)
    rag.oos_confidence = float(oos_conf)
    res = rag.ask(question, top_k=int(top_k), interpret_with_ai=bool(use_llm))
    probs = {k: float(v) for k, v in res["scope_probs"].items()}
    return render_answer(res), render_sources(res["chunks"]), probs, render_diagnostics(res)


with gr.Blocks(title="Meta Legal Agreements Assistant") as demo:
    gr.Markdown(
        "# 📜 Meta Legal Agreements Assistant\n"
        "Ask a question about Meta’s **Terms of Service, Privacy Policy, Cookies Policy, Community "
        "Standards or AI Terms**. Answers cite the exact passages they come from; if the answer "
        "isn’t in Meta’s published documents, the assistant says so and routes the question "
        "to a topic for a human agent."
    )
    with gr.Row(equal_height=False):
        with gr.Column(scale=3):
            question = gr.Textbox(
                label="Your question",
                placeholder="e.g. Does Meta use my public posts to train its AI models?",
                lines=2,
                autofocus=True,
            )
            with gr.Row():
                ask_btn = gr.Button("Ask", variant="primary", scale=3)
                clear_btn = gr.ClearButton(value="Clear", scale=1)
            gr.Examples(EXAMPLES, inputs=question, label="Try an example")
            answer_out = gr.Markdown(
                _card("off", "Answer", "Your answer will appear here."), elem_id="answer"
            )
            gr.Markdown("### Sources")
            sources_out = gr.Markdown("_Sources will appear here._")
        with gr.Column(scale=2):
            scope_out = gr.Label(label="Question topic — fine-tuned MiniLM classifier", num_top_classes=5)
            diag_out = gr.Markdown()
            with gr.Accordion("Settings", open=False):
                use_llm = gr.Checkbox(
                    value=HAS_LLM,
                    interactive=HAS_LLM,
                    label="Write an AI answer from the passages" + ("" if HAS_LLM else " (no API key on this Space)"),
                )
                top_k = gr.Slider(1, 6, value=DEFAULT_TOP_K, step=1, label="Passages to retrieve")
                min_sim = gr.Slider(0.0, 1.0, value=DEFAULT_MIN_SIM, step=0.01, label="Answer threshold (similarity)")
                oos_conf = gr.Slider(0.0, 1.0, value=DEFAULT_OOS_CONF, step=0.05, label="Out-of-scope confidence to refuse")
            with gr.Accordion("How it works", open=False):
                gr.Markdown(
                    "1. **Retrieve**: the question is embedded with `google/embeddinggemma-2` and compared "
                    "with section-level chunks of Meta’s published legal pages.\n"
                    "2. **Classify**: a MiniLM model fine-tuned on 280 labelled questions predicts one of "
                    "5 topics:\n"
                    + "\n".join(f"   - *{c}*: {DEFINITIONS[c]}" for c in CATEGORIES)
                    + "\n3. **Decide**: refuse if the topic is *Out of scope* with high confidence, or if no "
                    "passage passes the similarity threshold; otherwise answer **only** from the passages, "
                    "with [n] citations.\n\n"
                    f"Code, data and evaluation: [{REPO_URL.split('/')[-1]}]({REPO_URL})"
                )

    clear_btn.add([question, answer_out, sources_out, scope_out, diag_out])
    gr.on(
        triggers=[ask_btn.click, question.submit],
        fn=answer,
        inputs=[question, top_k, min_sim, oos_conf, use_llm],
        outputs=[answer_out, sources_out, scope_out, diag_out],
    )

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="blue"), css=CSS)
