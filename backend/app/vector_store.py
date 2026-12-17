"""ChromaDB storage and semantic search over document chunks."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from app.ingestion import Chunk
from app.lexical import BM25Index, reciprocal_rank_fusion

CANDIDATES = 50  # results each retriever contributes before the rankings are fused


@dataclass(frozen=True)
class SearchResult:
    chunks: list[Chunk]  # best first
    top_similarity: float  # cosine similarity of the closest chunk to the query (0 if none)


class VectorStore:
    """Keeps the chunks of the current session in a single Chroma collection.
    Chroma embeds documents and queries with the configured SentenceTransformer model."""

    def __init__(
        self,
        path: Path,
        collection_name: str,
        embedding_model: str,
        hybrid: bool = True,
        embedding_function: chromadb.EmbeddingFunction | None = None,
    ) -> None:
        self._client = chromadb.PersistentClient(path=str(path))
        self._collection_name = collection_name
        self._embedding_fn = embedding_function or SentenceTransformerEmbeddingFunction(
            model_name=embedding_model
        )
        self._hybrid = hybrid
        self._collection = self._get_or_create_collection()
        self._load_keyword_index()

    def _get_or_create_collection(self) -> chromadb.Collection:
        return self._client.get_or_create_collection(
            name=self._collection_name,
            embedding_function=self._embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

    def _load_keyword_index(self) -> None:
        """Build the BM25 index in memory from what Chroma stores (cheap: no embeddings)."""
        stored = self._collection.get(include=["documents", "metadatas"])
        self._ids = list(stored["ids"])
        self._chunks = [
            Chunk(text=text, source=str(meta["source"]), page=int(meta["page"]))
            for text, meta in zip(stored["documents"], stored["metadatas"], strict=True)
        ]
        self._bm25 = BM25Index([chunk.text for chunk in self._chunks])

    def count(self) -> int:
        return self._collection.count()

    def replace(self, chunks: Sequence[Chunk]) -> None:
        """Delete every stored chunk and index ``chunks`` in their place."""
        self._client.delete_collection(self._collection_name)
        self._collection = self._get_or_create_collection()

        batch_size = self._client.get_max_batch_size()
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            self._collection.add(
                ids=[f"chunk-{i}" for i in range(start, start + len(batch))],
                documents=[chunk.text for chunk in batch],
                metadatas=[{"source": chunk.source, "page": chunk.page} for chunk in batch],
            )
        self._load_keyword_index()

    def search(self, query: str, k: int) -> SearchResult:
        """Return the ``k`` best chunks for ``query``, best first.

        Hybrid mode fuses the semantic ranking (Chroma) with the keyword ranking (BM25);
        otherwise only the semantic ranking is used. ``top_similarity`` is always the semantic
        similarity of the closest chunk, whatever the final order, so it measures how related
        the question is to the documents at all."""
        if not self._chunks:
            return SearchResult(chunks=[], top_similarity=0.0)
        pool = min(max(k, CANDIDATES), len(self._chunks))
        result = self._collection.query(query_texts=[query], n_results=pool)
        index_of = {chunk_id: i for i, chunk_id in enumerate(self._ids)}
        ranking = [index_of[chunk_id] for chunk_id in result["ids"][0]]
        top_similarity = 1 - result["distances"][0][0]  # Chroma returns cosine *distance*
        if self._hybrid:
            ranking = reciprocal_rank_fusion([ranking, self._bm25.search(query, pool)])
        return SearchResult([self._chunks[i] for i in ranking[:k]], top_similarity)
