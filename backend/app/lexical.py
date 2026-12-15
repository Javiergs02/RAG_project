"""Keyword search (BM25) and the fusion of several rankings into one.

Dense embeddings find text with a similar *meaning* but can miss exact terms (file extensions,
menu names, option names). BM25 scores the opposite way: it rewards chunks that contain the
query's words, especially rare ones. Combining both rankings is called hybrid retrieval.
"""

import math
import re
from collections import Counter
from collections.abc import Sequence

TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lower-case alphanumeric words. No stemming and no stop-word list: BM25's IDF term
    already gives common words such as "the" almost no weight."""
    return TOKEN.findall(text.lower())


class BM25Index:
    """Okapi BM25 over a fixed list of documents.

    For each query word: idf * tf * (k1 + 1) / (tf + k1 * norm), summed over the query, where
    tf is the word's count in the document and norm = 1 - b + b * length / average length.

    ``k1`` controls how fast repeating a word stops helping; ``b`` how strongly long documents
    are penalised (0 = not at all, 1 = fully normalised by length).
    """

    def __init__(self, documents: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self._k1, self._b = k1, b
        tokenized = [tokenize(document) for document in documents]
        self._lengths = [len(tokens) for tokens in tokenized]
        self._average_length = sum(self._lengths) / len(self._lengths) if tokenized else 0.0
        self._postings: dict[str, list[tuple[int, int]]] = {}  # word -> [(doc index, count)]
        for index, tokens in enumerate(tokenized):
            for word, count in Counter(tokens).items():
                self._postings.setdefault(word, []).append((index, count))
        total = len(tokenized)
        self._idf = {
            word: math.log(1 + (total - len(postings) + 0.5) / (len(postings) + 0.5))
            for word, postings in self._postings.items()
        }

    def scores(self, query: str) -> list[float]:
        """BM25 score of every document for ``query`` (0 when no query word appears)."""
        result = [0.0] * len(self._lengths)
        for word in set(tokenize(query)):
            for index, count in self._postings.get(word, ()):
                norm = 1 - self._b + self._b * self._lengths[index] / self._average_length
                result[index] += (
                    self._idf[word] * count * (self._k1 + 1) / (count + self._k1 * norm)
                )
        return result

    def search(self, query: str, k: int) -> list[int]:
        """Indices of the ``k`` best documents, best first. Documents with score 0 are left out."""
        scores = self.scores(query)
        best = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]
        return [i for i in best if scores[i] > 0]


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], k: int = 60) -> list[int]:
    """Merge several best-first rankings of item ids into one.

    Each item earns ``1 / (k + rank)`` from every ranking that contains it (rank starts at 1),
    and items are ordered by total. Only positions matter, never raw scores, so rankings with
    incomparable scales (cosine similarity vs BM25) can be combined. ``k`` = 60 is the value
    from the original paper; a larger ``k`` flattens the advantage of the very first places.
    """
    totals: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            totals[item] = totals.get(item, 0.0) + 1 / (k + rank)
    return sorted(totals, key=lambda item: (-totals[item], item))
