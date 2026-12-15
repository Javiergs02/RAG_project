import pytest

from app.chunking import (
    chunk_by_sentences,
    chunk_by_words,
    count_characters,
    remove_dot_leaders,
    split_sentences,
)


def count_words(units: list[str]) -> list[int]:
    """A stand-in for a tokenizer: one 'token' per word."""
    return [len(unit.split()) for unit in units]


# --- remove_dot_leaders ---


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Chapter 1 ........ 12", "Chapter 1 12"),
        ("Chapter 1 . . . . . . . 12", "Chapter 1 12"),
        (". . . . . . . . . .", ""),
        ("Wait... what", "Wait... what"),
        ("Step 1. Then step 2.", "Step 1. Then step 2."),
        ("a  b", "a b"),
    ],
)
def test_remove_dot_leaders(text, expected):
    assert remove_dot_leaders(text) == expected


# --- split_sentences ---


def test_sentences_are_split_at_terminator_followed_by_a_capital():
    assert split_sentences("One. Two! Three? Four.") == ["One.", "Two!", "Three?", "Four."]


@pytest.mark.parametrize(
    "text",
    ["Use e.g. the router.", "KiCad v10.0 is out.", "See Fig. 3 for details.", "Use A.b() here."],
)
def test_abbreviations_numbers_and_code_do_not_split_sentences(text):
    assert split_sentences(text) == [text]


# --- chunk_by_sentences ---

SENTENCES = "Alpha one two. Beta three four. Gamma five six. Delta seven eight. Epsilon nine ten."


def test_chunks_contain_only_whole_sentences():
    chunks = chunk_by_sentences(SENTENCES, count_words, max_size=7, overlap_size=0)

    assert chunks == [
        "Alpha one two. Beta three four.",
        "Gamma five six. Delta seven eight.",
        "Epsilon nine ten.",
    ]


def test_overlap_repeats_the_last_sentences_of_the_previous_chunk():
    chunks = chunk_by_sentences(SENTENCES, count_words, max_size=6, overlap_size=3)

    assert chunks == [
        "Alpha one two. Beta three four.",
        "Beta three four. Gamma five six.",
        "Gamma five six. Delta seven eight.",
        "Delta seven eight. Epsilon nine ten.",
    ]


def test_overlap_is_dropped_when_it_would_not_leave_room_for_the_next_sentence():
    chunks = chunk_by_sentences(SENTENCES, count_words, max_size=4, overlap_size=3)

    assert chunks[1] == "Beta three four."


def test_a_sentence_longer_than_the_limit_is_split_by_words():
    long_sentence = "Start " + " ".join(f"w{i}" for i in range(20)) + "."

    chunks = chunk_by_sentences(long_sentence, count_words, max_size=6, overlap_size=0)

    assert all(len(chunk.split()) <= 6 for chunk in chunks)
    assert " ".join(chunks) == long_sentence


def test_a_single_unit_larger_than_the_limit_is_kept_whole():
    chunks = chunk_by_words("short " + "x" * 50 + " end", count_characters, 10, 0)

    assert chunks == ["short", "x" * 50, "end"]


def test_empty_text_gives_no_chunks():
    assert chunk_by_sentences("", count_words, 10, 2) == []
    assert chunk_by_words("", count_words, 10, 2) == []


@pytest.mark.parametrize("chunker", [chunk_by_sentences, chunk_by_words])
@pytest.mark.parametrize(("max_size", "overlap"), [(0, 0), (-1, 0), (5, 5), (5, 6), (5, -1)])
def test_invalid_sizes_raise(chunker, max_size, overlap):
    with pytest.raises(ValueError):
        chunker("Some text here.", count_words, max_size, overlap)


# --- invariants shared by both chunkers ---


@pytest.mark.parametrize("chunker", [chunk_by_sentences, chunk_by_words])
@pytest.mark.parametrize(("max_size", "overlap"), [(5, 0), (12, 4), (30, 10), (100, 0)])
def test_chunks_cover_the_text_in_order_and_respect_the_limit(chunker, max_size, overlap):
    text = " ".join(f"Sentence number {i} has some words in it." for i in range(40))

    chunks = chunker(text, count_words, max_size, overlap)

    cursor, previous_end = 0, -1  # -1: the first chunk must start at offset 0
    for chunk in chunks:
        start = text.find(chunk, cursor)
        assert start >= 0, "chunk is not a contiguous part of the text, in order"
        assert start <= previous_end + 1, "text was skipped between two chunks"
        assert len(chunk.split()) <= max_size
        cursor, previous_end = start + 1, start + len(chunk)
    assert text.startswith(chunks[0])
    assert text.endswith(chunks[-1])
