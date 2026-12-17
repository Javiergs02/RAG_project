"""Second-stage ranking with a cross-encoder.

The retrievers (embeddings, BM25) score the question and each chunk *separately*, which is fast
but coarse. A cross-encoder reads the question and one chunk *together* and outputs a relevance
score. That is far more accurate but too slow for the whole corpus, so it only reorders the few
best candidates the retrievers found.
"""

from collections.abc import Sequence
from typing import Protocol


class PairScorer(Protocol):
    """What the reranker needs from a model: ``predict([(query, text), ...]) -> scores``."""

    def predict(self, pairs: Sequence[tuple[str, str]]) -> Sequence[float]: ...


class Reranker:
    def __init__(self, model_name: str, scorer: PairScorer | None = None) -> None:
        if scorer is None:
            from sentence_transformers import CrossEncoder  # slow import, only when used

            scorer = CrossEncoder(model_name)
        self._scorer = scorer

    def rank(self, query: str, texts: Sequence[str]) -> list[int]:
        """Indices of ``texts`` ordered from most to least relevant to ``query``.
        Ties keep their original order, so equal scores never shuffle the retrievers' ranking."""
        if not texts:
            return []
        scores = self._scorer.predict([(query, text) for text in texts])
        return sorted(range(len(texts)), key=lambda i: (-float(scores[i]), i))
