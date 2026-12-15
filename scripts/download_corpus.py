"""Download the open-licence PDFs used as the project's document corpus.

The PDFs are not stored in the repository (see corpus/SOURCES.md for their licences). This
script fetches them into ``data/corpus/`` and checks each file against a pinned SHA-256, so
everyone ends up with exactly the same documents.

Usage (from the repository root):  python scripts/download_corpus.py
Only the standard library is used, so no virtual environment is needed.
"""

import hashlib
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

CORPUS_DIR = Path("data/corpus")
KICAD_DOCS = "https://docs.kicad.org/10.0/en"
TIMEOUT_S = 120
# Some servers reject urllib's default "Python-urllib" agent, so we identify ourselves instead.
USER_AGENT = "rag-project-corpus-downloader/1.0"


@dataclass(frozen=True)
class CorpusDocument:
    path: str  # relative to CORPUS_DIR
    url: str
    sha256: str


DOCUMENTS = [
    # English corpus: KiCad 10.0 manuals.
    CorpusDocument(
        "en/getting_started_in_kicad.pdf",
        f"{KICAD_DOCS}/getting_started_in_kicad/getting_started_in_kicad.pdf",
        "bfac5c3e7a2983a924b4f962d32ee66eb45d030dd64a0a8f9ef42d53e2a8eee2",
    ),
    CorpusDocument(
        "en/kicad.pdf",
        f"{KICAD_DOCS}/kicad/kicad.pdf",
        "d488c62281b78b44cc04455ebc1ba592daf965308f26352f85aacb076510c6ea",
    ),
    CorpusDocument(
        "en/eeschema.pdf",
        f"{KICAD_DOCS}/eeschema/eeschema.pdf",
        "fd91d4e1931b8cf40212f87b9379f63f3a8599d66c16602e4c057dfda02e9788",
    ),
    CorpusDocument(
        "en/pcbnew.pdf",
        f"{KICAD_DOCS}/pcbnew/pcbnew.pdf",
        "c3412c68b3167fa9b0c7bdebba376bf00b90adf124a68c11119a0ec89eed9d0f",
    ),
    # Spanish document, reserved for the multilingual-embeddings experiment.
    CorpusDocument(
        "es/intef_arduino.pdf",
        "https://intef.es/wp-content/uploads/2023/01/Arduino.pdf",
        "72feebfd276e9ae2cd0b0e634148b9e9d6937161bd8b5eb249e03ea6aefdcbc5",
    ),
]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        # Read in 1 MiB blocks so large PDFs are never loaded into memory at once.
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, destination: Path) -> None:
    """Download ``url`` to ``destination``; the file only appears once it is complete."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response, partial.open("wb") as file:
        while block := response.read(1 << 20):
            file.write(block)
    partial.replace(destination)


def fetch(document: CorpusDocument) -> bool:
    """Make sure ``document`` is on disk with the expected content. Return True if it is."""
    destination = CORPUS_DIR / document.path
    if destination.exists() and sha256_of(destination) == document.sha256:
        print(f"ok        {document.path}")
        return True

    print(f"download  {document.path} ...")
    try:
        download(document.url, destination)
    except OSError as error:  # URLError and timeouts are OSError subclasses
        print(f"FAILED    {document.path}: {error}", file=sys.stderr)
        return False

    if sha256_of(destination) != document.sha256:
        destination.unlink()
        print(
            f"FAILED    {document.path}: the downloaded file differs from the pinned SHA-256. "
            "The publisher may have updated it; review it and update the hash in this script.",
            file=sys.stderr,
        )
        return False
    return True


def main() -> int:
    results = [fetch(document) for document in DOCUMENTS]
    print(f"{sum(results)}/{len(DOCUMENTS)} documents ready in {CORPUS_DIR}/")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
