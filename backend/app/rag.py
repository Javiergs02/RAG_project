"""The RAG pipeline: index documents, retrieve relevant chunks and generate answers."""

from collections.abc import Iterable
from dataclasses import dataclass

from app.config import Settings
from app.generation import AnswerGenerator
from app.ingestion import Chunk, extract_chunks
from app.vector_store import VectorStore


class NoTextExtractedError(ValueError):
    """Raised when none of the uploaded documents contains extractable text."""


@dataclass(frozen=True)
class Answer:
    text: str
    context: list[Chunk]


class RAGService:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._store = VectorStore(
            path=settings.chroma_path,
            collection_name=settings.collection_name,
            embedding_model=settings.embedding_model,
            hybrid=settings.hybrid_search,
        )
        self._generator = AnswerGenerator(host=settings.ollama_host, model=settings.llm_model)

    @property
    def indexed_chunks(self) -> int:
        return self._store.count()

    def index(self, documents: Iterable[tuple[str, bytes]]) -> int:
        """Replace the knowledge base with the given ``(filename, pdf_bytes)`` documents.
        Return the number of chunks indexed. The previous knowledge base is kept if no
        text can be extracted."""
        chunks = [
            chunk
            for filename, pdf_bytes in documents
            for chunk in extract_chunks(
                pdf_bytes,
                filename,
                chunk_size=self._settings.chunk_size,
                overlap=self._settings.chunk_overlap,
            )
        ]
        if not chunks:
            raise NoTextExtractedError("No text could be extracted from the documents")

        self._store.replace(chunks)
        return len(chunks)

    def answer(self, question: str) -> Answer:
        context = self._store.search(question, k=self._settings.top_k)
        return Answer(text=self._generator.generate(question, context), context=context)
