"""Chunking strategies that respect sentence boundaries and the embedding model's size limit.

A chunk's size is measured by a ``Measure`` function, so the same code can budget in characters
or in tokens (the unit the embedding model actually limits).
"""

import re
from collections import deque
from collections.abc import Callable

# Size of each unit of a list, in whatever unit the caller budgets in (characters, tokens...).
Measure = Callable[[list[str]], list[int]]

# Table-of-contents leaders: "Chapter 1 ........ 12" or "Chapter 1 . . . . . . 12".
_DOT_LEADERS = re.compile(r"(?:\s*\.){4,}")
# A sentence ends at . ! or ? followed by a space and a capital letter. Requiring the capital
# avoids false splits at "e.g. the", "v10.0 and" or "Fig. 3".
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def remove_dot_leaders(text: str) -> str:
    """Drop runs of four or more dots (contents-page leaders), keeping ordinary ellipses."""
    return " ".join(_DOT_LEADERS.sub(" ", text).split())


def split_sentences(text: str) -> list[str]:
    return [sentence for sentence in _SENTENCE_BOUNDARY.split(text) if sentence]


def count_characters(units: list[str]) -> list[int]:
    """Measure in characters, counting the space that joins each unit to the next."""
    return [len(unit) + 1 for unit in units]


def pack(units: list[str], sizes: list[int], max_size: int, overlap_size: int) -> list[str]:
    """Join consecutive units into chunks of at most ``max_size``. Each chunk starts with the
    last units of the previous one, as many as fit in ``overlap_size``. A single unit larger
    than ``max_size`` becomes a chunk of its own."""
    chunks: list[str] = []
    window: deque[tuple[str, int]] = deque()
    total = 0
    for unit, size in zip(units, sizes, strict=True):
        if window and total + size > max_size:
            chunks.append(" ".join(text for text, _ in window))
            while window and (total > overlap_size or total + size > max_size):
                total -= window.popleft()[1]
        window.append((unit, size))
        total += size
    if window:
        chunks.append(" ".join(text for text, _ in window))
    return chunks


def _check(max_size: int, overlap_size: int) -> None:
    if max_size <= 0:
        raise ValueError("max_size must be positive")
    if not 0 <= overlap_size < max_size:
        raise ValueError("overlap_size must be at least 0 and smaller than max_size")


def chunk_by_words(text: str, measure: Measure, max_size: int, overlap_size: int) -> list[str]:
    """Pack whole words, so no chunk starts or ends inside a word."""
    _check(max_size, overlap_size)
    words = text.split()
    return pack(words, measure(words), max_size, overlap_size)


def chunk_by_sentences(text: str, measure: Measure, max_size: int, overlap_size: int) -> list[str]:
    """Pack whole sentences. A sentence longer than ``max_size`` is split by words first."""
    _check(max_size, overlap_size)
    sentences = split_sentences(text)
    units: list[str] = []
    for sentence, size in zip(sentences, measure(sentences), strict=True):
        if size <= max_size:
            units.append(sentence)
        else:
            units.extend(chunk_by_words(sentence, measure, max_size, 0))
    return pack(units, measure(units), max_size, overlap_size)
