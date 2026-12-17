"""Application settings, read from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Runtime configuration. Each field can be overridden by the env var of the same name
    in upper case (e.g. ``OLLAMA_HOST``, ``TOP_K``)."""

    # Vector store
    chroma_path: Path = Path("data/chroma")
    collection_name: str = "session_documents"
    embedding_model: str = "all-MiniLM-L6-v2"

    # Chunking (in characters)
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # Retrieval and generation
    top_k: int = 3
    # Questions whose closest chunk is less similar than this get a "no information" reply
    # instead of an LLM answer. Tuned for all-MiniLM-L6-v2: recalibrate if the model changes.
    min_similarity: float = 0.5
    hybrid_search: bool = True  # fuse semantic and BM25 keyword rankings
    rerank: bool = False  # reorder the best candidates with a cross-encoder (+~2 s per question)
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_candidates: int = 15  # chunks the cross-encoder reads per question (~2 s on a CPU)
    llm_model: str = "llama3.2"
    ollama_host: str = "http://localhost:11434"

    # User feedback
    feedback_log_path: Path = Path("data/feedback.jsonl")


@lru_cache
def get_settings() -> Settings:
    return Settings()
