"""RAGService tests with fake collaborators (no models, no database)."""

import pytest

from app.config import Settings
from app.ingestion import Chunk
from app.rag import NoTextExtractedError, RAGService
from app.reranker import Reranker


class FakeStore:
    def __init__(self, chunks):
        self.chunks = chunks
        self.requested_k = None

    def search(self, query, k):
        self.requested_k = k
        return self.chunks[:k]

    def replace(self, chunks):
        self.chunks = list(chunks)

    def count(self):
        return len(self.chunks)


class FakeGenerator:
    def generate(self, question, context):
        return "answer from " + ",".join(chunk.text for chunk in context)


class PreferLastScorer:
    """Scores later chunks higher, so reranking visibly reverses the retrieval order."""

    def predict(self, pairs):
        return [float(i) for i, _ in enumerate(pairs)]


CHUNKS = [Chunk(f"text{i}", "a.pdf", i + 1) for i in range(10)]


def make(rerank, top_k=2, candidates=5):
    settings = Settings(rerank=rerank, top_k=top_k, rerank_candidates=candidates)
    store = FakeStore(CHUNKS)
    reranker = Reranker("unused", scorer=PreferLastScorer()) if rerank else None
    return RAGService(settings, store=store, generator=FakeGenerator(), reranker=reranker), store


def test_reranking_is_off_by_default():
    assert Settings().rerank is False


def test_without_reranker_the_store_order_is_kept():
    service, store = make(rerank=False)
    assert [c.text for c in service.retrieve("q")] == ["text0", "text1"]
    assert store.requested_k == 2


def test_reranker_chooses_among_the_candidates():
    service, store = make(rerank=True)
    assert [c.text for c in service.retrieve("q")] == ["text4", "text3"]
    assert store.requested_k == 5  # candidates, not top_k


def test_top_k_larger_than_candidates_still_returns_top_k():
    service, store = make(rerank=True, top_k=7, candidates=5)
    assert len(service.retrieve("q")) == 7
    assert store.requested_k == 7


def test_answer_uses_the_retrieved_context():
    service, _ = make(rerank=True)
    answer = service.answer("q")
    assert answer.text == "answer from text4,text3"
    assert [c.text for c in answer.context] == ["text4", "text3"]


def test_index_replaces_the_store_and_rejects_empty_documents():
    service, store = make(rerank=False)
    with pytest.raises(NoTextExtractedError):
        service.index([("empty.pdf", _blank_pdf())])
    assert store.count() == 10  # untouched


def _blank_pdf() -> bytes:
    import pymupdf

    doc = pymupdf.open()
    doc.new_page()
    return doc.tobytes()
