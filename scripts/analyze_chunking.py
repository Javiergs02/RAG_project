"""Compare chunking strategies on the document corpus.

Usage (from the repository root, with the backend dependencies installed):

    python scripts/download_corpus.py
    PYTHONPATH=backend python scripts/analyze_chunking.py                  # comparison table
    PYTHONPATH=backend python scripts/analyze_chunking.py --examples clean # sample bad chunks

For each strategy it reports how chunks are cut (mid-word, sentence boundaries), their content
quality (table-of-contents leaders, mostly numbers), and how they fit the embedding model (token
limit, redundancy from overlap). These numbers say how *clean* the chunks are, not whether
retrieval improves: that is measured with the evaluation set.
"""

import argparse
import random
import re
import statistics
import sys
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from app.chunking import (
    chunk_by_sentences,
    chunk_by_words,
    count_characters,
    remove_dot_leaders,
)
from app.config import Settings
from app.ingestion import extract_pages, split_text

CORPUS_DIR = Path("data/corpus/en")
CHUNK_CHARS, OVERLAP_CHARS = 1000, 200  # current production setting
CHUNK_TOKENS, OVERLAP_TOKENS = 200, 40  # about the same size, below MiniLM's 256-token limit
SHORT_CHUNK_CHARS = 250  # about two sentences: too little to answer a question on its own
LOW_TEXT_RATIO = 0.6  # letters / non-space characters below this: tables, numbers, symbols
DOT_LEADERS = re.compile(r"\.{4,}|(?:\. ){4,}")


@dataclass(frozen=True)
class Strategy:
    name: str
    description: str
    prepare: Callable[[str], str]  # cleaning applied to each page before chunking
    chunk: Callable[[str], list[str]]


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
        return self.page_text[self.start - 1 : self.start].isalnum() and self.text[0].isalnum()

    def ends_mid_word(self) -> bool:
        return self.page_text[self.end : self.end + 1].isalnum() and self.text[-1].isalnum()

    def starts_sentence(self) -> bool:
        return self.start == 0 or self.page_text[max(self.start - 2, 0) : self.start] in (
            ". ",
            "! ",
            "? ",
        )

    def ends_sentence(self) -> bool:
        return self.text.rstrip()[-1:] in (".", "!", "?")

    def letter_ratio(self) -> float:
        visible = [char for char in self.text if not char.isspace()]
        return sum(char.isalpha() for char in visible) / len(visible) if visible else 0.0


def build_strategies(count_tokens: Callable[[list[str]], list[int]]) -> list[Strategy]:
    def fixed(text: str) -> list[str]:
        return split_text(text, CHUNK_CHARS, OVERLAP_CHARS)

    by_words = partial(
        chunk_by_words, measure=count_tokens, max_size=CHUNK_TOKENS, overlap_size=OVERLAP_TOKENS
    )
    sentences_chars = partial(
        chunk_by_sentences,
        measure=count_characters,
        max_size=CHUNK_CHARS,
        overlap_size=OVERLAP_CHARS,
    )
    sentences_tokens = partial(
        chunk_by_sentences, measure=count_tokens, max_size=CHUNK_TOKENS, overlap_size=OVERLAP_TOKENS
    )
    return [
        Strategy("current", "fixed 1000-char windows (today)", str, fixed),
        Strategy("clean", "current + dot leaders removed", remove_dot_leaders, fixed),
        Strategy("words-tok", "whole words, 200-token budget", remove_dot_leaders, by_words),
        Strategy(
            "sent-char", "whole sentences, 1000-char budget", remove_dot_leaders, sentences_chars
        ),
        Strategy(
            "sent-tok", "whole sentences, 200-token budget", remove_dot_leaders, sentences_tokens
        ),
    ]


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


def collect(strategy: Strategy, pages: list[tuple[str, int, str]]) -> tuple[list[Piece], list[str]]:
    """Chunk every page. Return the pieces and the prepared (cleaned) page texts."""
    pieces, prepared = [], []
    for document, page_number, raw_text in pages:
        page_text = strategy.prepare(raw_text)
        prepared.append(page_text)
        chunks = strategy.chunk(page_text)
        for chunk, start in zip(chunks, locate(page_text, chunks), strict=True):
            pieces.append(Piece(chunk, page_text, start, document, page_number))
    return pieces, prepared


def load_pages(corpus_dir: Path) -> list[tuple[str, int, str]]:
    return [
        (pdf.name, number, text)
        for pdf in sorted(corpus_dir.glob("*.pdf"))
        for number, text in extract_pages(pdf.read_bytes(), pdf.name)
    ]


def measure(strategy: Strategy, pages, tokenizer, limit: int) -> dict[str, str]:
    pieces, prepared = collect(strategy, pages)
    total = len(pieces)

    def share(count: int) -> str:
        return f"{100 * count / total:.1f}%"

    # +2 for the [CLS] and [SEP] tokens the model adds, which count against its limit.
    tokens = [len(ids) + 2 for ids in tokenizer([p.text for p in pieces])["input_ids"]]
    corpus_tokens = sum(len(ids) for ids in tokenizer([t for t in prepared if t])["input_ids"])
    ignored = sum(max(count - limit, 0) for count in tokens)
    return {
        "chunks": f"{total:,}",
        "mean tokens per chunk": f"{statistics.mean(tokens):.0f}",
        "start mid-word": share(sum(p.starts_mid_word() for p in pieces)),
        "end mid-word": share(sum(p.ends_mid_word() for p in pieces)),
        "start at sentence start": share(sum(p.starts_sentence() for p in pieces)),
        "end at sentence end": share(sum(p.ends_sentence() for p in pieces)),
        f"shorter than {SHORT_CHUNK_CHARS} chars": share(
            sum(len(p.text) < SHORT_CHUNK_CHARS for p in pieces)
        ),
        "dot leaders (contents)": share(sum(bool(DOT_LEADERS.search(p.text)) for p in pieces)),
        "mostly numbers/symbols": share(sum(p.letter_ratio() < LOW_TEXT_RATIO for p in pieces)),
        f"over {limit} tokens": share(sum(count > limit for count in tokens)),
        "tokens never seen": f"{100 * ignored / sum(tokens):.1f}%",
        "redundancy (indexed/corpus)": f"{sum(tokens) / corpus_tokens:.2f}x",
    }


def print_table(strategies: list[Strategy], results: list[dict[str, str]]) -> None:
    labels = list(results[0])
    width = max(len(label) for label in labels) + 2
    column = max(len(s.name) for s in strategies) + 2
    print(" " * width + "".join(s.name.rjust(column) for s in strategies))
    for label in labels:
        print(label.ljust(width) + "".join(result[label].rjust(column) for result in results))
    print()
    for strategy in strategies:
        print(f"  {strategy.name:<{column - 1}} {strategy.description}")


def show_examples(strategy: Strategy, pages) -> None:
    pieces, _ = collect(strategy, pages)
    groups = {
        "cut in the middle of a word at both ends": [
            p for p in pieces if p.starts_mid_word() and p.ends_mid_word()
        ],
        "dot leaders (contents pages)": [p for p in pieces if DOT_LEADERS.search(p.text)],
        "mostly numbers or symbols": [p for p in pieces if p.letter_ratio() < LOW_TEXT_RATIO],
        "very short": [p for p in pieces if len(p.text) < SHORT_CHUNK_CHARS],
    }
    for title, selected in groups.items():
        print(f"\n--- {title}  ({len(selected):,} found)")
        for piece in random.Random(0).sample(selected, min(3, len(selected))):
            text = piece.text
            shown = text if len(text) <= 260 else f"{text[:130]} [...] {text[-110:]}"
            print(f"  {piece.document} p.{piece.page}: {shown!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--examples", metavar="STRATEGY", help="show sample chunks for one strategy"
    )
    args = parser.parse_args()

    if not CORPUS_DIR.is_dir():
        print(f"{CORPUS_DIR} not found. Run: python scripts/download_corpus.py", file=sys.stderr)
        return 1

    from sentence_transformers import SentenceTransformer  # slow import, only needed here

    model = SentenceTransformer(Settings().embedding_model)
    limit = model.max_seq_length  # read it first: it is derived from the tokenizer setting below
    tokenizer = model.tokenizer
    tokenizer.model_max_length = 10**9  # we count tokens on purpose; silence the length warning

    def count_tokens(units: list[str]) -> list[int]:
        return [len(ids) for ids in tokenizer(units, add_special_tokens=False)["input_ids"]]

    strategies = build_strategies(count_tokens)
    pages = load_pages(CORPUS_DIR)
    print(
        f"{len({d for d, _, _ in pages})} documents, {len(pages):,} pages, "
        f"{sum(len(t) for _, _, t in pages):,} characters. "
        f"Embedding model: {Settings().embedding_model} (limit {limit} tokens)\n"
    )

    if args.examples:
        chosen = {s.name: s for s in strategies}.get(args.examples)
        if chosen is None:
            print(
                f"unknown strategy; choose one of: {[s.name for s in strategies]}", file=sys.stderr
            )
            return 1
        show_examples(chosen, pages)
        return 0

    results = [measure(s, pages, tokenizer, limit) for s in strategies]
    print_table(strategies, results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
