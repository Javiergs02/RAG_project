"""Fixtures shared by the API tests: a fake RAG service and a client wired to it."""

import pytest
from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.ingestion import Chunk
from app.main import app, get_rag_service
from app.rag import Answer


class FakeRAGService:
    """Stands in for RAGService: no ChromaDB, no embedding model, no Ollama.

    Tests set ``indexed_chunks``, ``answer_result`` or ``error`` to script its behaviour and read
    ``indexed_documents`` / ``questions`` to see how the API called it."""

    def __init__(self) -> None:
        self.indexed_chunks = 0
        self.answer_result = Answer(text="respuesta", context=[Chunk("texto", "a.pdf", 1)])
        self.error: Exception | None = None
        self.indexed_documents: list[tuple[str, bytes]] = []
        self.questions: list[str] = []

    def index(self, documents) -> int:
        if self.error:
            raise self.error
        self.indexed_documents = list(documents)
        self.indexed_chunks = 7
        return self.indexed_chunks

    def answer(self, question: str) -> Answer:
        if self.error:
            raise self.error
        self.questions.append(question)
        return self.answer_result


@pytest.fixture
def rag() -> FakeRAGService:
    return FakeRAGService()


@pytest.fixture
def feedback_log(tmp_path):
    return tmp_path / "feedback.jsonl"


@pytest.fixture
def client(rag, feedback_log):
    """A client whose app uses the fake service and writes feedback to a temp file.

    Not used as a context manager on purpose: that would run the app's lifespan and load the
    real embedding model."""
    app.dependency_overrides[get_rag_service] = lambda: rag
    app.dependency_overrides[get_settings] = lambda: Settings(feedback_log_path=feedback_log)
    yield TestClient(app)
    app.dependency_overrides.clear()
