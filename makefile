.PHONY: help install collect index scope-data train-classifier eval-classifier eval-retrieval eval-rag app test clean

PY ?= python

help:
	@echo "Reproduce the project end to end (see README):"
	@echo "  make install           Install requirements"
	@echo "  make collect           Parse saved HTML snapshots -> data/processed/docs.jsonl"
	@echo "  make index             Embed chunks with EmbeddingGemma -> data/processed/gemma2_chunk_index.npz"
	@echo "  make scope-data        Build scope dataset from TSV -> data/eval/scope_*.jsonl"
	@echo "  make train-classifier  Fine-tune MiniLM -> models/, results/classifier_minilm.json"
	@echo "  make eval-classifier   MiniLM vs baselines -> results/classifier_baselines.md (needs OPENROUTER_API_KEY, or SKIP_LLM=1)"
	@echo "  make eval-retrieval    Retrieval Recall@k / MRR on the RAG test set"
	@echo "  make eval-rag          RAG vs base model vs plain prompt (needs OPENROUTER_API_KEY)"
	@echo "  make app               Run the Gradio app locally"
	@echo "  make test              Run the offline test suite"

install:
	$(PY) -m pip install -r requirements.txt

collect:
	$(PY) -m src.collect.parse

index:
	$(PY) -m src.rag.gemma_retriever --build-index

scope-data:
	$(PY) -m src.eval.build_scope_data

train-classifier: scope-data
	$(PY) -m src.classifier.train_minilm_classifier

eval-classifier:
	$(PY) -m src.eval.eval_classifier_baselines $(if $(SKIP_LLM),--skip-llm,)

eval-retrieval:
	$(PY) -m src.eval.eval_retrieval

eval-rag:
	$(PY) -m src.eval.eval_rag_baselines

app:
	$(PY) app.py

test:
	$(PY) -m pytest -q

clean:
	find . -type d -name "__pycache__" -prune -exec rm -rf {} \; || true
