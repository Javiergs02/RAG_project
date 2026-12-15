"""Retrieval metrics: did the retriever return a chunk from a page that answers the question?

A retrieved chunk is identified by ``(document, page)``. It counts as relevant when that pair
is one of the question's relevant pages. No LLM is involved, so the numbers are cheap and
deterministic.
"""

from collections.abc import Sequence
from dataclasses import dataclass

Location = tuple[str, int]  # (document, page)


def first_relevant_rank(retrieved: Sequence[Location], relevant: set[Location]) -> int | None:
    """1-based rank of the first relevant result, or None if there is none."""
    for rank, location in enumerate(retrieved, start=1):
        if location in relevant:
            return rank
    return None


def hit_at_k(rank: int | None, k: int) -> bool:
    """True when the first relevant result is within the top ``k``."""
    return rank is not None and rank <= k


def reciprocal_rank(rank: int | None, k: int) -> float:
    """1/rank of the first relevant result, 0 when it is missing or beyond ``k``."""
    return 1 / rank if hit_at_k(rank, k) else 0.0


@dataclass(frozen=True)
class RetrievalScores:
    hit_rates: dict[int, float]  # k -> fraction of questions with a relevant result in the top k
    mrr: float  # mean reciprocal rank, cut at the largest k
    questions: int


def score(ranks: Sequence[int | None], ks: Sequence[int]) -> RetrievalScores:
    """Aggregate the first-relevant ranks of several questions."""
    if not ranks:
        raise ValueError("no questions to score")
    if not ks:
        raise ValueError("at least one k is required")
    total = len(ranks)
    return RetrievalScores(
        hit_rates={k: sum(hit_at_k(r, k) for r in ranks) / total for k in ks},
        mrr=sum(reciprocal_rank(r, max(ks)) for r in ranks) / total,
        questions=total,
    )
