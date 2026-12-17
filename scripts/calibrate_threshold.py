"""Calibrate the minimum-similarity threshold that makes the app decline unanswerable questions.

Usage (from the repository root, after ``python scripts/download_corpus.py``):

    PYTHONPATH=backend:. python scripts/calibrate_threshold.py

For every question it takes the cosine similarity of the closest chunk (what
``VectorStore.search`` reports as ``top_similarity``) and shows, for several thresholds, how many
answerable questions would still be answered and how many unanswerable ones would be declined.
"Unanswerable" = the 5 dataset questions without evidence + the questions in
``evaluation/out_of_scope.json``.
"""

import sys
from pathlib import Path

import numpy as np
from evaluation.dataset import load_dataset, load_out_of_scope

from app.config import Settings
from app.ingestion import extract_chunks

CORPUS_DIR = Path("data/corpus/en")
THRESHOLDS = (0.40, 0.45, 0.50, 0.55, 0.60, 0.65)


def auc(positive: np.ndarray, negative: np.ndarray) -> float:
    """Probability that a random answerable question scores above a random unanswerable one."""
    wins = (positive[:, None] > negative[None, :]) + 0.5 * (positive[:, None] == negative[None, :])
    return float(wins.mean())


def main() -> int:
    if not CORPUS_DIR.is_dir():
        print(f"{CORPUS_DIR} not found. Run: python scripts/download_corpus.py", file=sys.stderr)
        return 1

    from sentence_transformers import SentenceTransformer  # slow import, only needed here

    settings = Settings()
    model = SentenceTransformer(settings.embedding_model)
    chunks = [
        chunk
        for path in sorted(CORPUS_DIR.glob("*.pdf"))
        for chunk in extract_chunks(
            path.read_bytes(), path.name, settings.chunk_size, settings.chunk_overlap
        )
    ]
    matrix = model.encode([c.text for c in chunks], batch_size=64, normalize_embeddings=True)

    def top_similarity(questions: list[str]) -> np.ndarray:
        vectors = model.encode(questions, normalize_embeddings=True)
        return (vectors @ matrix.T).max(axis=1)

    dataset = load_dataset()
    answerable = top_similarity([q.question for q in dataset if q.answerable])
    declined = top_similarity(
        [q.question for q in dataset if not q.answerable] + load_out_of_scope()
    )
    print(
        f"{len(answerable)} answerable, {len(declined)} unanswerable questions. "
        f"AUC = {auc(answerable, declined):.3f}"
    )
    print(f"top similarity, answerable:   {answerable.min():.3f} - {answerable.max():.3f}")
    print(f"top similarity, unanswerable: {declined.min():.3f} - {declined.max():.3f}\n")
    print("threshold  answerable still answered  unanswerable declined")
    for threshold in THRESHOLDS:
        kept = (answerable >= threshold).mean()
        refused = (declined < threshold).mean()
        marker = "  <- default" if threshold == settings.min_similarity else ""
        print(f"  {threshold:.2f}      {kept:>8.1%}                  {refused:>8.1%}{marker}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
