"""The RAG pipeline: index documents, retrieve relevant chunks and generate answers."""

from collections.abc import Iterable
from dataclasses import dataclass

from app.config import Settings
from app.generation import AnswerGenerator
from app.ingestion import Chunk, extract_chunks
from app.reranker import Reranker
from app.vector_store import SearchResult, VectorStore

NO_INFORMATION_ANSWER = (
    "No he encontrado información relevante sobre esa pregunta en los documentos indexados."
)


class NoTextExtractedError(ValueError):
    """Raised when none of the uploaded documents contains extractable text."""


@dataclass(frozen=True)
class Answer:
    text: str
    context: list[Chunk]


class RAGService:
    def __init__(
        self,
        settings: Settings,
        store: VectorStore | None = None,
        generator: AnswerGenerator | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        """The collaborators are built from ``settings`` unless given (tests pass fakes)."""
        self._settings = settings
        self._store = store or VectorStore(
            path=settings.chroma_path,
            collection_name=settings.collection_name,
            embedding_model=settings.embedding_model,
            hybrid=settings.hybrid_search,
        )
        self._generator = generator or AnswerGenerator(
            host=settings.ollama_host, model=settings.llm_model
        )
        if reranker is None and settings.rerank:
            reranker = Reranker(settings.rerank_model)
        self._reranker = reranker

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

    def retrieve(self, question: str) -> SearchResult:
        """The ``top_k`` chunks that best answer ``question``. With a reranker, the retrievers
        propose ``rerank_candidates`` chunks and the cross-encoder picks the best ``top_k``."""
        k = self._settings.top_k
        if self._reranker is None:
            return self._store.search(question, k=k)
        found = self._store.search(question, k=max(k, self._settings.rerank_candidates))
        order = self._reranker.rank(question, [chunk.text for chunk in found.chunks])
        return SearchResult([found.chunks[i] for i in order[:k]], found.top_similarity)

    def answer(self, question: str) -> Answer:
        """Answer from the documents, or say so (without calling the LLM, and with no sources)
        when nothing in them is similar enough to the question."""
        found = self.retrieve(question)
        if found.top_similarity < self._settings.min_similarity:
            return Answer(text=NO_INFORMATION_ANSWER, context=[])
        return Answer(text=self._generator.generate(question, found.chunks), context=found.chunks)
