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
from app.lexical import BM25Index, reciprocal_rank_fusion
from app.reranker import Reranker
from app.vector_store import CANDIDATES

KS = (1, 3, 5, 10)
MAX_K = max(KS)
POOL = CANDIDATES  # same pool as production, so the numbers match the real pipeline
RERANK_DEPTHS = (10, 15, 20, 30)  # hybrid candidates the cross-encoder reorders
MODES = ("dense", "bm25", "hybrid", *(f"rerank@{d}" for d in RERANK_DEPTHS))
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def embed(model, texts: list[str]) -> np.ndarray:
    return model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--strategies", nargs="+", help="names to evaluate (default: all)")
    parser.add_argument("--misses", metavar="STRATEGY", help="list questions missed in the top 3")
    parser.add_argument("--mode", choices=MODES, default="dense", help="retriever for --misses")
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

    reranker = Reranker(RERANK_MODEL)
    questions = load_dataset()
    answerable = [q for q in questions if q.answerable]
    unanswerable = [q for q in questions if not q.answerable]
    query_vectors = embed(model, [q.question for q in questions])
    vectors = dict(zip((q.id for q in questions), query_vectors, strict=True))
    pages = load_pages(CORPUS_DIR)

    rows, top1_rows = [], []
    for strategy in strategies:
        locations, texts = [], []
        for document, page, text in pages:
            for chunk in strategy.chunk(strategy.prepare(text)):
                locations.append((document, page))
                texts.append(chunk)
        matrix = embed(model, texts)

        bm25 = BM25Index(texts)
        ranks = {mode: {} for mode in MODES}
        top1 = {}
        for q in questions:
            similarities = matrix @ vectors[q.id]
            dense = np.argsort(-similarities)[:POOL].tolist()
            top1[q.id] = float(similarities[dense[0]])
            if not q.answerable:
                continue
            relevant = {(p.document, p.page) for p in q.relevant}
            keyword = bm25.search(q.question, POOL)
            hybrid = reciprocal_rank_fusion([dense, keyword])
            rankings = {"dense": dense, "bm25": keyword, "hybrid": hybrid}
            for depth in RERANK_DEPTHS:
                candidates = hybrid[:depth]
                reordered = reranker.rank(q.question, [texts[i] for i in candidates])
                rankings[f"rerank@{depth}"] = [candidates[i] for i in reordered]
            for mode, order in rankings.items():
                found = [locations[i] for i in order[:MAX_K]]
                ranks[mode][q.id] = first_relevant_rank(found, relevant)

        answerable_top1 = np.mean([top1[q.id] for q in answerable])
        unanswerable_top1 = np.mean([top1[q.id] for q in unanswerable])
        for mode in MODES:
            scores = score([ranks[mode][q.id] for q in answerable], KS)
            rows.append((f"{strategy.name}/{mode}", len(texts), scores))
        top1_rows.append((strategy.name, answerable_top1, unanswerable_top1))
        ranks = ranks[args.mode]

        if args.misses == strategy.name:
            print(f"Questions with no relevant chunk in the top 3 for '{strategy.name}':")
            for q in answerable:
                if not (ranks[q.id] and ranks[q.id] <= 3):
                    where = ", ".join(f"{p.document} p{p.page}" for p in q.relevant)
                    print(f"  {q.id} rank={ranks[q.id]}  {q.question}  [{where}]")
            print()

    header = "retriever".ljust(20) + "chunks".rjust(7)
    header += "".join(f"hit@{k}".rjust(8) for k in KS) + f"{'MRR@' + str(MAX_K):>9}"
    print(f"{len(answerable)} answerable questions, {len(unanswerable)} unanswerable\n")
    print(header)
    for name, chunks, s in rows:
        line = name.ljust(20) + f"{chunks:>7}"
        print(line + "".join(f"{s.hit_rates[k]:>8.1%}" for k in KS) + f"{s.mrr:>9.3f}")
    print("\nmean top-1 cosine similarity (answerable / unanswerable):")
    for name, ans, unans in top1_rows:
        print(f"  {name:<11} {ans:.3f} / {unans:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
