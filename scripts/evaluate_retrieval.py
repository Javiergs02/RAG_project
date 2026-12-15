"""Score retrieval quality of each chunking strategy on the evaluation dataset.

Usage (from the repository root, after ``python scripts/download_corpus.py``):

    PYTHONPATH=backend:. python scripts/evaluate_retrieval.py
    PYTHONPATH=backend:. python scripts/evaluate_retrieval.py --strategies current sent-tok
    PYTHONPATH=backend:. python scripts/evaluate_retrieval.py --misses sent-tok

For every strategy it chunks the English corpus, embeds the chunks, retrieves the top results
for each answerable question and checks whether a chunk comes from a relevant (document, page).
Search is exact cosine similarity over normalised vectors (the same ranking Chroma's HNSW index
approximates), which keeps this script independent of the database.
"""

import argparse
import sys

import numpy as np
from analyze_chunking import CORPUS_DIR, build_strategies, load_pages
from evaluation.dataset import load_dataset
from evaluation.metrics import first_relevant_rank, score

from app.config import Settings

KS = (1, 3, 5, 10)
MAX_K = max(KS)


def embed(model, texts: list[str]) -> np.ndarray:
    return model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--strategies", nargs="+", help="names to evaluate (default: all)")
    parser.add_argument("--misses", metavar="STRATEGY", help="list questions missed in the top 3")
    args = parser.parse_args()

    if not CORPUS_DIR.is_dir():
        print(f"{CORPUS_DIR} not found. Run: python scripts/download_corpus.py", file=sys.stderr)
        return 1

    from sentence_transformers import SentenceTransformer  # slow import, only needed here

    model = SentenceTransformer(Settings().embedding_model)
    limit = model.max_seq_length  # read first: it follows the tokenizer setting below
    tokenizer = model.tokenizer
    tokenizer.model_max_length = 10**9  # we count tokens on purpose
    model.max_seq_length = limit  # but encoding must still truncate like production does

    def count_tokens(units: list[str]) -> list[int]:
        return [len(ids) for ids in tokenizer(units, add_special_tokens=False)["input_ids"]]

    strategies = build_strategies(count_tokens)
    wanted = set(args.strategies or [s.name for s in strategies] + [args.misses or ""])
    strategies = [s for s in strategies if s.name in wanted]
    if not strategies:
        print("no matching strategy", file=sys.stderr)
        return 1

    questions = load_dataset()
    answerable = [q for q in questions if q.answerable]
    unanswerable = [q for q in questions if not q.answerable]
    query_vectors = embed(model, [q.question for q in questions])
    vectors = dict(zip((q.id for q in questions), query_vectors, strict=True))
    pages = load_pages(CORPUS_DIR)

    rows = []
    for strategy in strategies:
        locations, texts = [], []
        for document, page, text in pages:
            for chunk in strategy.chunk(strategy.prepare(text)):
                locations.append((document, page))
                texts.append(chunk)
        matrix = embed(model, texts)

        ranks, top1 = {}, {}
        for q in questions:
            similarities = matrix @ vectors[q.id]
            order = np.argsort(-similarities)[:MAX_K]
            top1[q.id] = float(similarities[order[0]])
            if q.answerable:
                relevant = {(p.document, p.page) for p in q.relevant}
                ranks[q.id] = first_relevant_rank([locations[i] for i in order], relevant)

        scores = score([ranks[q.id] for q in answerable], KS)
        answerable_top1 = np.mean([top1[q.id] for q in answerable])
        unanswerable_top1 = np.mean([top1[q.id] for q in unanswerable])
        rows.append((strategy.name, len(texts), scores, answerable_top1, unanswerable_top1))

        if args.misses == strategy.name:
            print(f"Questions with no relevant chunk in the top 3 for '{strategy.name}':")
            for q in answerable:
                if not (ranks[q.id] and ranks[q.id] <= 3):
                    where = ", ".join(f"{p.document} p{p.page}" for p in q.relevant)
                    print(f"  {q.id} rank={ranks[q.id]}  {q.question}  [{where}]")
            print()

    header = "strategy".ljust(11) + "chunks".rjust(7)
    header += "".join(f"hit@{k}".rjust(8) for k in KS) + f"{'MRR@' + str(MAX_K):>9}"
    header += "  top1 sim (answerable / unanswerable)"
    print(f"{len(answerable)} answerable questions, {len(unanswerable)} unanswerable\n")
    print(header)
    for name, chunks, s, ans, unans in rows:
        line = name.ljust(11) + f"{chunks:>7}"
        line += "".join(f"{s.hit_rates[k]:>8.1%}" for k in KS) + f"{s.mrr:>9.3f}"
        print(line + f"  {ans:.3f} / {unans:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
