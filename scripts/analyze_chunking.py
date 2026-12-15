"""Measure how well a chunking strategy cuts the document corpus.

Usage (from the repository root, with the backend dependencies installed):

    python scripts/download_corpus.py
    PYTHONPATH=backend python scripts/analyze_chunking.py

It splits every page of the English corpus with the chunker used by the backend and reports
how often chunks start or end in the middle of a word, how many are too short or are mostly
numbers or dot leaders (tables of contents, indexes), and how much page boilerplate repeats.
"""

import random
import re
import statistics
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from app.config import Settings
from app.ingestion import extract_pages, split_text

CORPUS_DIR = Path("data/corpus/en")
CHUNK_SIZE = 1000
OVERLAP = 200
SHORT_CHUNK_CHARS = 250  # about two sentences: too little to answer a question on its own
LOW_TEXT_RATIO = 0.6  # letters / non-space characters below this: tables, numbers, symbols
DOT_LEADERS = re.compile(r"\.{4,}|(?:\. ){4,}")  # "Chapter 1 ........ 12" in tables of contents
BOILERPLATE_PREFIX_CHARS = 40

# A chunking strategy turns the text of one page into pieces of that text.
Chunker = Callable[[str], list[str]]


def baseline_chunker(page_text: str) -> list[str]:
    return split_text(page_text, CHUNK_SIZE, OVERLAP)


@dataclass(frozen=True)
class Piece:
    """A chunk together with the page text around it, to judge where it was cut."""

    text: str
    page_text: str
    start: int
    document: str
    page: int

    @property
    def end(self) -> int:
        return self.start + len(self.text)

    def starts_mid_word(self) -> bool:
        before = self.page_text[self.start - 1 : self.start]
        return before.isalnum() and self.text[0].isalnum()

    def ends_mid_word(self) -> bool:
        after = self.page_text[self.end : self.end + 1]
        return after.isalnum() and self.text[-1].isalnum()

    def starts_sentence(self) -> bool:
        return self.start == 0 or self.page_text[max(self.start - 2, 0) : self.start][-2:] in (
            ". ",
            "! ",
            "? ",
        )

    def ends_sentence(self) -> bool:
        return self.text.rstrip()[-1:] in (".", "!", "?")

    def letter_ratio(self) -> float:
        visible = [char for char in self.text if not char.isspace()]
        return sum(char.isalpha() for char in visible) / len(visible) if visible else 0.0


def locate(page_text: str, chunks: list[str]) -> list[int]:
    """Start offset of each chunk inside ``page_text`` (chunks are in page order)."""
    starts, cursor = [], 0
    for chunk in chunks:
        start = page_text.find(chunk, cursor)
        if start < 0:
            raise ValueError("a chunk is not a substring of its page")
        starts.append(start)
        cursor = start + 1
    return starts


def collect_pieces(corpus_dir: Path, chunker: Chunker) -> tuple[list[Piece], list[tuple[str, str]]]:
    """Chunk every PDF of ``corpus_dir``. Return the pieces and every (document, page text)."""
    pieces, pages = [], []
    for pdf_path in sorted(corpus_dir.glob("*.pdf")):
        for page_number, page_text in extract_pages(pdf_path.read_bytes(), pdf_path.name):
            pages.append((pdf_path.name, page_text))
            chunks = chunker(page_text)
            for chunk, start in zip(chunks, locate(page_text, chunks), strict=True):
                pieces.append(Piece(chunk, page_text, start, pdf_path.name, page_number))
    return pieces, pages


def row(label: str, count: int, total: int) -> None:
    print(f"  {label:<34}{100 * count / total:5.1f} %  ({count:,})")


def report(pieces: list[Piece], pages: list[tuple[str, str]]) -> None:
    total = len(pieces)
    lengths = [len(piece.text) for piece in pieces]
    non_empty = [text for _, text in pages if text]
    blank_pages = len(pages) - len(non_empty)

    print(
        f"Documents: {len({document for document, _ in pages})}   pages: {len(pages):,} "
        f"({blank_pages} without text)   characters: {sum(map(len, non_empty)):,}"
    )
    print(
        f"Chunks:    {total:,}   length mean {statistics.mean(lengths):.0f}, "
        f"median {statistics.median(lengths):.0f}, min {min(lengths)}, max {max(lengths)}"
    )

    print("\nWhere chunks are cut")
    row("start in the middle of a word", sum(p.starts_mid_word() for p in pieces), total)
    row("end in the middle of a word", sum(p.ends_mid_word() for p in pieces), total)
    row("start at the start of a sentence", sum(p.starts_sentence() for p in pieces), total)
    row("end at the end of a sentence", sum(p.ends_sentence() for p in pieces), total)

    print("\nContent quality")
    row(
        f"shorter than {SHORT_CHUNK_CHARS} characters",
        sum(len(p.text) < SHORT_CHUNK_CHARS for p in pieces),
        total,
    )
    row("mostly numbers or symbols", sum(p.letter_ratio() < LOW_TEXT_RATIO for p in pieces), total)
    row(
        "contain dot leaders (contents)",
        sum(bool(DOT_LEADERS.search(p.text)) for p in pieces),
        total,
    )

    prefixes = Counter(text[:BOILERPLATE_PREFIX_CHARS] for text in non_empty)
    print(f"\nMost repeated page openings (first {BOILERPLATE_PREFIX_CHARS} characters of a page)")
    for prefix, count in prefixes.most_common(3):
        print(f"  {count:4d} pages  {prefix!r}")


def embedding_report(pieces: list[Piece]) -> None:
    """How the chunks fit the embedding model: its token limit and the time to index them."""
    from sentence_transformers import SentenceTransformer  # slow import, only needed here

    model = SentenceTransformer(Settings().embedding_model)
    limit = model.max_seq_length
    texts = [piece.text for piece in pieces]
    token_counts = [len(ids) for ids in model.tokenizer(texts, truncation=False)["input_ids"]]
    ignored = sum(max(count - limit, 0) for count in token_counts)

    print(
        f"\nEmbedding model: {Settings().embedding_model} (reads at most {limit} tokens per text)"
    )
    print(
        f"  tokens per chunk: mean {statistics.mean(token_counts):.0f}, "
        f"median {statistics.median(token_counts):.0f}, max {max(token_counts)}"
    )
    row(
        f"chunks longer than {limit} tokens",
        sum(count > limit for count in token_counts),
        len(texts),
    )
    print(f"  tokens the model never sees:      {100 * ignored / sum(token_counts):5.1f} %")

    sample = random.Random(0).sample(texts, min(100, len(texts)))
    started = time.perf_counter()
    model.encode(sample, batch_size=32)
    per_chunk = (time.perf_counter() - started) / len(sample)
    print(
        f"  estimated indexing time:          {per_chunk * len(texts) / 60:5.1f} min (this machine)"
    )


def show_examples(pieces: list[Piece], title: str, selected: list[Piece], count: int = 3) -> None:
    print(f"\n--- {title}  ({len(selected):,} found)")
    for piece in random.Random(0).sample(selected, min(count, len(selected))):
        flat = (
            piece.text
            if len(piece.text) <= 260
            else f"{piece.text[:130]} [...] {piece.text[-110:]}"
        )
        print(f"  {piece.document} p.{piece.page}: {flat!r}")


def main() -> int:
    if not CORPUS_DIR.is_dir():
        print(f"{CORPUS_DIR} not found. Run: python scripts/download_corpus.py", file=sys.stderr)
        return 1
    pieces, pages = collect_pieces(CORPUS_DIR, baseline_chunker)
    report(pieces, pages)
    embedding_report(pieces)
    show_examples(
        pieces,
        "cut in the middle of a word at both ends",
        [p for p in pieces if p.starts_mid_word() and p.ends_mid_word()],
    )
    show_examples(
        pieces,
        "table of contents or index (dot leaders)",
        [p for p in pieces if DOT_LEADERS.search(p.text)],
    )
    show_examples(
        pieces,
        "mostly numbers or symbols",
        [p for p in pieces if p.letter_ratio() < LOW_TEXT_RATIO and not DOT_LEADERS.search(p.text)],
    )
    show_examples(
        pieces,
        "very short (page tails)",
        [p for p in pieces if len(p.text) < SHORT_CHUNK_CHARS],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
