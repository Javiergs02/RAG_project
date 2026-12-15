import pymupdf
import pytest

from app.ingestion import InvalidPDFError, extract_chunks, split_text

# --- split_text: pure function, no PDFs needed ---


def test_empty_text_gives_no_chunks():
    assert split_text("", chunk_size=10, overlap=2) == []


def test_text_shorter_than_chunk_size_is_a_single_chunk():
    assert split_text("hola", chunk_size=10, overlap=2) == ["hola"]


def test_text_of_exactly_chunk_size_has_no_redundant_tail_chunk():
    # Regression: the original loop also emitted a last chunk fully contained in the previous one.
    assert split_text("abcdefghij", chunk_size=10, overlap=2) == ["abcdefghij"]


def test_chunks_have_the_expected_content_and_overlap():
    assert split_text("abcdefghij", chunk_size=4, overlap=1) == ["abcd", "defg", "ghij"]


@pytest.mark.parametrize("length", [1, 9, 10, 11, 25, 100, 1000])
@pytest.mark.parametrize(("chunk_size", "overlap"), [(10, 0), (10, 3), (7, 6), (1, 0)])
def test_chunks_cover_the_whole_text_without_losing_or_repeating_anything(
    length, chunk_size, overlap
):
    text = "".join(chr(ord("a") + i % 26) for i in range(length))

    chunks = split_text(text, chunk_size, overlap)

    rebuilt = chunks[0] + "".join(chunk[overlap:] for chunk in chunks[1:])
    assert rebuilt == text
    assert all(0 < len(chunk) <= chunk_size for chunk in chunks)
    assert all(len(chunk) > overlap for chunk in chunks[1:]), "a chunk adds no new text"


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(0, 0), (-5, 0), (10, 10), (10, 11), (10, -1)],
)
def test_invalid_parameters_raise_instead_of_looping_forever(chunk_size, overlap):
    with pytest.raises(ValueError):
        split_text("some text", chunk_size, overlap)


# --- extract_chunks: PDFs built in memory ---


def make_pdf(*pages: str) -> bytes:
    """Build a PDF with one page per string (an empty string gives a blank page)."""
    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 545, 790), text, fontsize=12)
    return document.tobytes()


def test_chunks_carry_the_file_name_and_their_page_number():
    pdf = make_pdf("Texto de la primera página.", "Texto de la segunda página.")

    chunks = extract_chunks(pdf, "manual.pdf", chunk_size=1000, overlap=200)

    assert [(chunk.source, chunk.page) for chunk in chunks] == [
        ("manual.pdf", 1),
        ("manual.pdf", 2),
    ]
    assert "primera" in chunks[0].text
    assert "segunda" in chunks[1].text


def test_blank_pages_are_skipped_but_page_numbers_are_kept():
    pdf = make_pdf("Primera", "", "Tercera")

    chunks = extract_chunks(pdf, "manual.pdf", chunk_size=1000, overlap=200)

    assert [chunk.page for chunk in chunks] == [1, 3]


def test_whitespace_and_line_breaks_are_collapsed():
    pdf = make_pdf("uno\n\ndos     tres")

    chunks = extract_chunks(pdf, "manual.pdf", chunk_size=1000, overlap=200)

    assert chunks[0].text == "uno dos tres"


def test_a_long_page_is_split_into_several_chunks_of_the_same_page():
    pdf = make_pdf("palabra " * 100)

    chunks = extract_chunks(pdf, "manual.pdf", chunk_size=200, overlap=50)

    assert len(chunks) > 1
    assert {chunk.page for chunk in chunks} == {1}


@pytest.mark.parametrize("not_a_pdf", [b"", b"this is not a pdf"])
def test_invalid_pdf_raises_with_the_file_name(not_a_pdf):
    with pytest.raises(InvalidPDFError) as error:
        extract_chunks(not_a_pdf, "roto.pdf", chunk_size=1000, overlap=200)

    assert error.value.filename == "roto.pdf"
