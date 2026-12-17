"""Loader and structural validation for the evaluation question set.

Each question records where its answer is in the corpus (document, page and a literal quote), so
retrieval can be scored without a language model: a retrieved chunk is correct if it comes from
one of the question's relevant pages. Questions with no relevant pages are *unanswerable*: the
corpus does not contain the answer and the system should say so.

``page`` is the PDF page index, starting at 1. It is the number the application reports as a
source, and it differs from the number printed on the page.
"""

import json
from dataclasses import dataclass
from pathlib import Path

QUESTION_TYPES = {"fact", "howto", "concept", "list", "unanswerable"}
DEFAULT_PATH = Path(__file__).parent / "eval_dataset.json"


class DatasetError(ValueError):
    """The dataset file does not follow the expected structure."""


@dataclass(frozen=True)
class RelevantPage:
    document: str
    page: int
    evidence: str  # literal text of the page that supports the answer


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    ground_truth: str
    type: str
    relevant: tuple[RelevantPage, ...]

    @property
    def answerable(self) -> bool:
        return bool(self.relevant)


def _parse_relevant(question_id: str, raw: object) -> RelevantPage:
    if not isinstance(raw, dict) or set(raw) != {"document", "page", "evidence"}:
        raise DatasetError(f"{question_id}: each relevant entry needs document, page, evidence")
    document, page, evidence = raw["document"], raw["page"], raw["evidence"]
    if not isinstance(document, str) or not document:
        raise DatasetError(f"{question_id}: document must be a non-empty string")
    if not isinstance(page, int) or isinstance(page, bool) or page < 1:
        raise DatasetError(f"{question_id}: page must be an integer >= 1, got {page!r}")
    if not isinstance(evidence, str) or not evidence.strip():
        raise DatasetError(f"{question_id}: evidence must be a non-empty string")
    return RelevantPage(document, page, evidence)


def _parse_question(raw: object, position: int) -> Question:
    if not isinstance(raw, dict):
        raise DatasetError(f"entry {position}: expected an object")
    expected = {"id", "question", "ground_truth", "type", "relevant"}
    if set(raw) != expected:
        raise DatasetError(f"entry {position}: fields must be exactly {sorted(expected)}")

    question_id = raw["id"]
    for field in ("id", "question", "ground_truth", "type"):
        if not isinstance(raw[field], str) or not raw[field].strip():
            raise DatasetError(f"entry {position}: {field} must be a non-empty string")
    if raw["type"] not in QUESTION_TYPES:
        raise DatasetError(f"{question_id}: type must be one of {sorted(QUESTION_TYPES)}")
    if not isinstance(raw["relevant"], list):
        raise DatasetError(f"{question_id}: relevant must be a list")

    relevant = tuple(_parse_relevant(question_id, item) for item in raw["relevant"])
    if (raw["type"] == "unanswerable") != (not relevant):
        raise DatasetError(
            f"{question_id}: a question is unanswerable if and only if it has no relevant pages"
        )
    return Question(question_id, raw["question"], raw["ground_truth"], raw["type"], relevant)


def load_dataset(path: Path = DEFAULT_PATH) -> list[Question]:
    """Load and validate the dataset. Raise ``DatasetError`` on any structural problem."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise DatasetError("the dataset must be a non-empty list of questions")

    questions = [_parse_question(item, position) for position, item in enumerate(raw, start=1)]
    for field in ("id", "question"):
        values = [getattr(question, field) for question in questions]
        duplicates = {value for value in values if values.count(value) > 1}
        if duplicates:
            raise DatasetError(f"duplicate {field}: {sorted(duplicates)}")
    return questions


OUT_OF_SCOPE_PATH = Path(__file__).with_name("out_of_scope.json")


def load_out_of_scope(path: Path = OUT_OF_SCOPE_PATH) -> list[str]:
    """Questions the corpus cannot answer, used to calibrate the similarity threshold.
    Unlike the main dataset they have no ground truth: the right behaviour is to decline."""
    try:
        questions = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetError(f"cannot read {path}: {exc}") from exc
    if not isinstance(questions, list) or not all(
        isinstance(q, str) and q.strip() for q in questions
    ):
        raise DatasetError("out-of-scope file must be a list of non-empty strings")
    if len(set(questions)) != len(questions):
        raise DatasetError("duplicate out-of-scope questions")
    return questions
