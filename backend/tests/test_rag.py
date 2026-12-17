"""RAGService tests with fake collaborators (no models, no database)."""

import pytest

from app.config import Settings
from app.ingestion import Chunk
from app.rag import NO_INFORMATION_ANSWER, NoTextExtractedError, RAGService
from app.reranker import Reranker
from app.vector_store import SearchResult


class FakeStore:
    def __init__(self, chunks, similarity=0.9):
        self.chunks = chunks
        self.similarity = similarity
        self.requested_k = None

    def search(self, query, k):
        self.requested_k = k
        return SearchResult(self.chunks[:k], self.similarity)

    def replace(self, chunks):
        self.chunks = list(chunks)

    def count(self):
        return len(self.chunks)


class FakeGenerator:
    calls = 0

    def generate(self, question, context):
        self.calls += 1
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
    assert [c.text for c in service.retrieve("q").chunks] == ["text0", "text1"]
    assert store.requested_k == 2


def test_reranker_chooses_among_the_candidates():
    service, store = make(rerank=True)
    assert [c.text for c in service.retrieve("q").chunks] == ["text4", "text3"]
    assert store.requested_k == 5  # candidates, not top_k


def test_top_k_larger_than_candidates_still_returns_top_k():
    service, store = make(rerank=True, top_k=7, candidates=5)
    assert len(service.retrieve("q").chunks) == 7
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


def make_with_similarity(similarity, min_similarity=0.5):
    settings = Settings(rerank=False, min_similarity=min_similarity)
    generator = FakeGenerator()
    store = FakeStore(CHUNKS, similarity)
    return RAGService(settings, store=store, generator=generator), generator


def test_unrelated_question_gets_a_fixed_reply_without_calling_the_llm():
    service, generator = make_with_similarity(0.3)
    answer = service.answer("capital of Australia?")
    assert answer.text == NO_INFORMATION_ANSWER
    assert answer.context == []
    assert generator.calls == 0


@pytest.mark.parametrize("similarity", [0.5, 0.9])
def test_similarity_at_or_above_the_threshold_is_answered(similarity):
    service, generator = make_with_similarity(similarity)
    assert service.answer("q").context
    assert generator.calls == 1


def test_threshold_zero_disables_the_check():
    service, _ = make_with_similarity(0.0, min_similarity=0.0)
    assert service.answer("q").context
