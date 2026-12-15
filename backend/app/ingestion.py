"""PDF text extraction and chunking."""

import logging
from dataclasses import dataclass

import pymupdf

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Chunk:
    """A piece of a document's text, with the page it comes from."""

    text: str
    source: str
    page: int


class InvalidPDFError(ValueError):
    """Raised when an uploaded file cannot be opened as a PDF."""

    def __init__(self, filename: str) -> None:
        super().__init__(f"{filename!r} is not a valid PDF")
        self.filename = filename


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split ``text`` into windows of ``chunk_size`` characters, each overlapping the
    previous one by ``overlap`` characters."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be at least 0 and smaller than chunk_size")

    chunks = []
    for start in range(0, len(text), chunk_size - overlap):
        chunks.append(text[start : start + chunk_size])
        if start + chunk_size >= len(text):
            break
    return chunks


def extract_chunks(pdf_bytes: bytes, filename: str, chunk_size: int, overlap: int) -> list[Chunk]:
    """Extract the text of every page of a PDF and split it into chunks tagged with
    the file name and page number."""
    try:
        document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except pymupdf.FileDataError as exc:
        raise InvalidPDFError(filename) from exc

    chunks = []
    with document:
        for page_number, page in enumerate(document, start=1):
            text = " ".join(page.get_text().split())
            chunks.extend(
                Chunk(text=piece, source=filename, page=page_number)
                for piece in split_text(text, chunk_size, overlap)
            )

    logger.info("Extracted %d chunks from %s", len(chunks), filename)
    return chunks
