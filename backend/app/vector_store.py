"""ChromaDB storage and semantic search over document chunks."""

from collections.abc import Sequence
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from app.ingestion import Chunk


class VectorStore:
    """Keeps the chunks of the current session in a single Chroma collection.
    Chroma embeds documents and queries with the configured SentenceTransformer model."""

    def __init__(self, path: Path, collection_name: str, embedding_model: str) -> None:
        self._client = chromadb.PersistentClient(path=str(path))
        self._collection_name = collection_name
        self._embedding_fn = SentenceTransformerEmbeddingFunction(model_name=embedding_model)
        self._collection = self._get_or_create_collection()

    def _get_or_create_collection(self) -> chromadb.Collection:
        return self._client.get_or_create_collection(
            name=self._collection_name,
            embedding_function=self._embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )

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

    def search(self, query: str, k: int) -> list[Chunk]:
        """Return the ``k`` chunks most similar to ``query``, most similar first."""
        result = self._collection.query(query_texts=[query], n_results=k)
        return [
            Chunk(text=text, source=str(metadata["source"]), page=int(metadata["page"]))
            for text, metadata in zip(result["documents"][0], result["metadatas"][0], strict=True)
        ]
