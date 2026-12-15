"""Check that the evaluation questions are grounded in the downloaded corpus.

Usage (from the repository root, after ``python scripts/download_corpus.py``):

    PYTHONPATH=backend:. python scripts/validate_eval_dataset.py

Errors (exit code 1): the document or page does not exist, or the quoted evidence is not a
literal part of that page. Warnings: another page contains most of the same text, so it may
also answer the question and should perhaps be listed as relevant.
"""

import re
import sys
from collections import Counter
from pathlib import Path

from evaluation.dataset import DatasetError, load_dataset

from app.ingestion import extract_pages

CORPUS_DIR = Path("data/corpus/en")
SHINGLE_WORDS = 5  # consecutive words compared when looking for repeated text
DUPLICATE_COVERAGE = 0.5  # share of the evidence found on another page to raise a warning


def shingles(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i : i + SHINGLE_WORDS]) for i in range(len(words) - SHINGLE_WORDS + 1)}


def main() -> int:
    if not CORPUS_DIR.is_dir():
        print(f"{CORPUS_DIR} not found. Run: python scripts/download_corpus.py", file=sys.stderr)
        return 1
    try:
        questions = load_dataset()
    except DatasetError as error:
        print(f"ERROR  malformed dataset: {error}", file=sys.stderr)
        return 1

    corpus = {
        pdf.name: dict(extract_pages(pdf.read_bytes(), pdf.name))
        for pdf in sorted(CORPUS_DIR.glob("*.pdf"))
    }
    page_shingles = {
        (document, page): shingles(text)
        for document, pages in corpus.items()
        for page, text in pages.items()
    }

    errors = warnings = 0
    for question in questions:
        listed = {(item.document, item.page) for item in question.relevant}
        for item in question.relevant:
            page_text = corpus.get(item.document, {}).get(item.page)
            if page_text is None:
                print(f"ERROR  {question.id}: {item.document} page {item.page} does not exist")
                errors += 1
            elif item.evidence not in page_text:
                print(f"ERROR  {question.id}: evidence not found on {item.document} p.{item.page}")
                errors += 1
                continue

            evidence = shingles(item.evidence)
            if not evidence:
                continue
            for key, other in page_shingles.items():
                if (
                    key not in listed
                    and len(evidence & other) / len(evidence) >= DUPLICATE_COVERAGE
                ):
                    print(
                        f"WARN   {question.id}: {key[0]} p.{key[1]} repeats the evidence of "
                        f"{item.document} p.{item.page}"
                    )
                    warnings += 1

    by_document = Counter(item.document for q in questions for item in q.relevant[:1])
    by_type = Counter(q.type for q in questions)
    print(f"\n{len(questions)} questions checked: {errors} errors, {warnings} warnings")
    print("primary page per document:", dict(sorted(by_document.items())))
    print("by type:", dict(sorted(by_type.items())))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
