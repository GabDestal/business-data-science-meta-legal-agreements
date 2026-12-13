"""Offline tests for the answer / refuse decision rule (no models, no network)."""
import pytest

from src.classifier.labels import CATEGORIES, OUT_OF_SCOPE
from src.rag import pipeline
from src.rag.pipeline import (
    ANSWERED,
    EXCERPTS_ONLY,
    REFUSAL,
    REFUSED_BY_LLM,
    REFUSED_NOT_FOUND,
    REFUSED_OUT_OF_SCOPE,
    PolicyRAG,
)

CHUNK = {"doc_id": "fb-terms", "title": "Terms", "section": "3", "text": "You own your content.",
         "url": "https://example.org", "score": 0.8}


class StubRetriever:
    def __init__(self, chunks):
        self.chunks = chunks

    def retrieve(self, query, top_k=3, min_similarity=0.25):
        return [c for c in self.chunks if c["score"] > min_similarity][:top_k]


class StubClassifier:
    def __init__(self, label, confidence):
        self.out = {"label": label, "confidence": confidence, "probs": {label: confidence}}

    def classify(self, text):
        return self.out


def make_rag(chunks, label=CATEGORIES[3], conf=0.9, **kw):
    return PolicyRAG(retriever=StubRetriever(chunks), scope_classifier=StubClassifier(label, conf), **kw)


@pytest.fixture(autouse=True)
def no_api_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)


def test_confident_out_of_scope_is_refused_and_hides_passages():
    res = make_rag([CHUNK], label=OUT_OF_SCOPE, conf=0.95).ask("sourdough recipe?")
    assert res["status"] == REFUSED_OUT_OF_SCOPE
    assert res["answer"] == REFUSAL and res["abstained"] and res["chunks"] == []


def test_unsure_out_of_scope_does_not_block_a_good_match():
    res = make_rag([CHUNK], label=OUT_OF_SCOPE, conf=0.4, oos_confidence=0.6).ask("who owns my posts?")
    assert res["status"] == EXCERPTS_ONLY and not res["abstained"]


def test_low_similarity_is_refused_and_keeps_routing_label():
    low = dict(CHUNK, score=0.1)
    res = make_rag([low], min_similarity=0.25).ask("exact fine in euros?")
    assert res["status"] == REFUSED_NOT_FOUND
    assert res["answer"] == REFUSAL and res["scope_label"] == CATEGORIES[3]
    assert res["top_similarity"] == pytest.approx(0.1)  # real score shown, not 0


def test_without_api_key_returns_passages():
    res = make_rag([CHUNK]).ask("who owns my posts?")
    assert res["status"] == EXCERPTS_ONLY and res["chunks"]


def test_llm_answer_and_llm_refusal(monkeypatch):
    rag = make_rag([CHUNK])
    monkeypatch.setattr(pipeline, "generate_answer", lambda q, c, m: "You keep ownership [1].")
    assert rag.ask("q")["status"] == ANSWERED
    monkeypatch.setattr(pipeline, "generate_answer", lambda q, c, m: REFUSAL)
    res = rag.ask("q")
    assert res["status"] == REFUSED_BY_LLM and res["abstained"]


def test_llm_error_falls_back_to_passages(monkeypatch):
    def boom(*a):
        raise ConnectionError("down")

    monkeypatch.setattr(pipeline, "generate_answer", boom)
    res = make_rag([CHUNK]).ask("q")
    assert res["status"] == EXCERPTS_ONLY and "ConnectionError" in res["llm_error"]
