"""Score the RAG pipeline's answers with RAGAS, using a local Ollama model as the judge.

Two steps, so the slow one can be repeated without the other:

    # 1. Answer the dataset questions with the real pipeline (needs Ollama + the corpus)
    PYTHONPATH=backend:. python scripts/evaluate_ragas.py generate --limit 5

    # 2. Score the saved answers with a judge model (RAGAS needs a model that can produce
    #    structured JSON: a 3B model such as llama3.2 fails most of the time, 7B+ works)
    PYTHONPATH=backend:. python scripts/evaluate_ragas.py judge --judge-model qwen2.5:7b

Install the extra dependencies first: ``pip install -r backend/requirements-eval.txt``.
Metrics: faithfulness (is the answer supported by the retrieved chunks?), answer relevancy (does
it address the question?), context precision / recall (are the retrieved chunks the useful ones /
do they contain what the reference answer says?). Failed scores are counted and left out of the
averages, never replaced by zero.
"""

import argparse
import asyncio
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

from evaluation.dataset import load_dataset

from app.config import Settings

CORPUS_DIR = Path("data/corpus/en")
ANSWERS_PATH = Path("data/ragas_answers.json")
RESULTS_PATH = Path("data/ragas_results.json")


def generate(limit: int | None, output: Path) -> int:
    """Answer the answerable questions and save question, reference, answer and contexts."""
    from app.rag import RAGService

    if not CORPUS_DIR.is_dir():
        print(f"{CORPUS_DIR} not found. Run: python scripts/download_corpus.py", file=sys.stderr)
        return 1
    questions = [q for q in load_dataset() if q.answerable][:limit]
    documents = [(path.name, path.read_bytes()) for path in sorted(CORPUS_DIR.glob("*.pdf"))]

    rows = []
    with tempfile.TemporaryDirectory() as directory:
        # min_similarity=0: every dataset question here is answerable, so never decline.
        service = RAGService(Settings(chroma_path=Path(directory), min_similarity=0.0))
        service.index(documents)
        for number, question in enumerate(questions, start=1):
            started = time.time()
            answer = service.answer(question.question)
            rows.append(
                {
                    "id": question.id,
                    "question": question.question,
                    "reference": question.ground_truth,
                    "answer": answer.text,
                    "contexts": [chunk.text for chunk in answer.context],
                }
            )
            elapsed = time.time() - started
            print(f"[{number}/{len(questions)}] {question.id} answered in {elapsed:.0f}s")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved {len(rows)} answers to {output}")
    return 0


async def score_rows(rows: list[dict], judge_model: str, judge_host: str) -> dict:
    from openai import AsyncOpenAI
    from ragas.embeddings import HuggingFaceEmbeddings
    from ragas.llms.base import llm_factory
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
    )

    # Ollama serves an OpenAI-compatible API under /v1, which is what RAGAS talks to.
    client = AsyncOpenAI(base_url=f"{judge_host.rstrip('/')}/v1", api_key="ollama", timeout=600)
    llm = llm_factory(judge_model, client=client)
    embeddings = HuggingFaceEmbeddings(model=Settings().embedding_model)
    metrics = {
        "faithfulness": (
            Faithfulness(llm=llm),
            lambda r: {
                "user_input": r["question"],
                "response": r["answer"],
                "retrieved_contexts": r["contexts"],
            },
        ),
        "answer_relevancy": (
            AnswerRelevancy(llm=llm, embeddings=embeddings),
            lambda r: {"user_input": r["question"], "response": r["answer"]},
        ),
        "context_precision": (
            ContextPrecision(llm=llm),
            lambda r: {
                "user_input": r["question"],
                "reference": r["reference"],
                "retrieved_contexts": r["contexts"],
            },
        ),
        "context_recall": (
            ContextRecall(llm=llm),
            lambda r: {
                "user_input": r["question"],
                "reference": r["reference"],
                "retrieved_contexts": r["contexts"],
            },
        ),
    }

    scores: dict[str, dict[str, float | None]] = {name: {} for name in metrics}
    for name, (metric, arguments) in metrics.items():
        for row in rows:
            started = time.time()
            try:
                value = (await metric.ascore(**arguments(row))).value
                valid = value is not None and value == value  # NaN is not a score
                scores[name][row["id"]] = float(value) if valid else None
            except Exception as error:  # the judge failed: record it, do not stop the run
                scores[name][row["id"]] = None
                print(f"  {name} {row['id']}: {type(error).__name__}", file=sys.stderr)
            print(f"{name:18} {row['id']}  {scores[name][row['id']]}  {time.time() - started:.0f}s")
    return scores


def judge(answers: Path, judge_model: str, judge_host: str, output: Path) -> int:
    if not answers.is_file():
        print(f"{answers} not found. Run the 'generate' step first.", file=sys.stderr)
        return 1
    rows = json.loads(answers.read_text(encoding="utf-8"))
    started = time.time()
    scores = asyncio.run(score_rows(rows, judge_model, judge_host))

    print(
        f"\njudge: {judge_model} @ {judge_host}, {len(rows)} questions, "
        f"{(time.time() - started) / 60:.1f} min"
    )
    print("metric              valid   mean")
    for name, per_question in scores.items():
        valid = [v for v in per_question.values() if v is not None]
        mean = f"{statistics.mean(valid):.3f}" if valid else "n/a"
        print(f"{name:18} {len(valid):>3}/{len(rows):<3}  {mean}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"judge": judge_model, "scores": scores}, indent=2), encoding="utf-8"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    steps = parser.add_subparsers(dest="step", required=True)

    gen = steps.add_parser("generate", help="answer the dataset questions with the pipeline")
    gen.add_argument("--limit", type=int, help="only the first N answerable questions")
    gen.add_argument("--output", type=Path, default=ANSWERS_PATH)

    score = steps.add_parser("judge", help="score the saved answers with RAGAS")
    score.add_argument("--judge-model", default="qwen2.5:7b")
    score.add_argument("--judge-host", default="http://127.0.0.1:11434")
    score.add_argument("--answers", type=Path, default=ANSWERS_PATH)
    score.add_argument("--output", type=Path, default=RESULTS_PATH)

    args = parser.parse_args()
    if args.step == "generate":
        return generate(args.limit, args.output)
    return judge(args.answers, args.judge_model, args.judge_host, args.output)


if __name__ == "__main__":
    sys.exit(main())
