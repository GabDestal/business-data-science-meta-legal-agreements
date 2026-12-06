---
title: Meta Legal & Policy RAG & Scope Classifier
emoji: 📜
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
---

# Understand better: an assistant for Meta's legal agreements

---
title: Meta Legal & Policy RAG & Scope Classifier
emoji: 📜
colorFrom: blue
colorTo: indigo
sdk: gradio
app_file: app.py
pinned: false
---

An AI assistant that explains Meta's Terms of Service, Privacy Policy and the policy pages they link to.

**Pipeline**

1. **RAG** over Meta's published legal documents. Answers cite document title, section
   and URL. When the retrieval score is below a threshold, or the LLM finds no
   support in the context, it refuses with
   *"I don't have information about this in Meta's published agreements."*
2. **Classifier** (fine-tuned small model), used only when the RAG refuses. It predicts
   `relevant` (0/1) and, if relevant, a routing `category` for a human agent.

## Repository layout

| Path | Content | Owner |
|---|---|---|
| `data/sources.csv` | Curated list of source URLs + retrieval metadata | Capucine |
| `data/raw/` | Saved HTML/PDF snapshots of the source pages | Capucine |
| `data/processed/docs.jsonl` | Parsed, section-level documents | Capucine |
| `data/eval/` | RAG test set (`rag_test.jsonl`), classifier data | Augustin / Gabriel |
| `src/collect/` | robots.txt checker, link extractor, HTML/PDF parser | Capucine |
| `src/rag/` | Chunking, embeddings, index, retrieval, answer generation | Georg |
| `src/classifier/` | Dataset schema, synthetic data generation, training, baselines | Augustin |
| `src/eval/` | Evaluation scripts → `results/` | Gabriel |
| `app/` | Gradio app for the Hugging Face Space | Georg |
| `notebooks/main.ipynb` | End-to-end reproducible run (Colab) | Georg |
| `report/` | 5-page PDF report | all |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then fill in HF_TOKEN; never commit .env
```

## Running each step

TODO: filled in as each module lands (collect → rag → classifier → eval → app).

## Deploying the Space

TODO (app PR).

## Data sources and licensing

- All documents are Meta's **public, non-login** legal and policy pages. The list, with
  source URL and retrieval date for every document, is in `data/sources.csv`.
- **No automated crawling.** `robots.txt` for `facebook.com` and `mbasic.facebook.com`
  disallows all generic crawlers (`User-agent: * / Disallow: /`), and every Meta domain's
  robots.txt states that automated collection requires Meta's written permission.
  Pages are therefore saved manually from a browser and parsed offline. See
  `src/collect/README.md` and `results/robots_report.md`.
- The documents are © Meta Platforms, Inc. and are used here for non-commercial academic
  purposes only.
- No personal data is collected. Classifier examples are synthetic (LLM-generated and
  manually reviewed), and generation prompts and seeds are stored in the repo.
