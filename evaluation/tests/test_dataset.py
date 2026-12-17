"""Tests for the evaluation dataset loader and the shipped dataset."""

import json

import pytest
from evaluation.dataset import DEFAULT_PATH, DatasetError, load_dataset, load_out_of_scope

KNOWN_DOCUMENTS = {
    "getting_started_in_kicad.pdf",
    "kicad.pdf",
    "eeschema.pdf",
    "pcbnew.pdf",
}


def valid_entry(**overrides):
    entry = {
        "id": "q01",
        "question": "What is KiCad?",
        "ground_truth": "An open-source EDA suite.",
        "type": "fact",
        "relevant": [{"document": "kicad.pdf", "page": 1, "evidence": "KiCad is"}],
    }
    entry.update(overrides)
    return entry


def write(tmp_path, entries):
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(entries), encoding="utf-8")
    return path


def test_shipped_dataset_has_expected_shape():
    questions = load_dataset(DEFAULT_PATH)
    assert len(questions) == 50
    assert sum(q.answerable for q in questions) == 45
    assert sum(not q.answerable for q in questions) == 5
    assert len({q.id for q in questions}) == 50


def test_shipped_dataset_only_references_known_documents():
    for q in load_dataset(DEFAULT_PATH):
        assert {page.document for page in q.relevant} <= KNOWN_DOCUMENTS


def test_loads_valid_entry(tmp_path):
    (question,) = load_dataset(write(tmp_path, [valid_entry()]))
    assert question.answerable
    assert question.relevant[0].page == 1


def test_unanswerable_entry_has_no_relevant_pages(tmp_path):
    entry = valid_entry(type="unanswerable", relevant=[])
    (question,) = load_dataset(write(tmp_path, [entry]))
    assert not question.answerable


@pytest.mark.parametrize(
    "entry",
    [
        valid_entry(type="trivia"),
        valid_entry(question=""),
        valid_entry(relevant=[]),
        valid_entry(type="unanswerable"),
        valid_entry(relevant=[{"document": "kicad.pdf", "page": 0, "evidence": "x"}]),
        valid_entry(relevant=[{"document": "kicad.pdf", "page": "3", "evidence": "x"}]),
        valid_entry(relevant=[{"document": "kicad.pdf", "page": 1}]),
        {k: v for k, v in valid_entry().items() if k != "ground_truth"},
        {**valid_entry(), "extra": 1},
    ],
)
def test_invalid_entries_are_rejected(tmp_path, entry):
    with pytest.raises(DatasetError):
        load_dataset(write(tmp_path, [entry]))


def test_duplicate_ids_and_questions_are_rejected(tmp_path):
    with pytest.raises(DatasetError):
        load_dataset(write(tmp_path, [valid_entry(), valid_entry(question="Other?")]))
    with pytest.raises(DatasetError):
        load_dataset(write(tmp_path, [valid_entry(), valid_entry(id="q02")]))


def test_out_of_scope_questions_load_and_do_not_overlap_the_dataset():
    out_of_scope = load_out_of_scope()
    assert len(out_of_scope) >= 20
    assert not set(out_of_scope) & {q.question for q in load_dataset()}


@pytest.mark.parametrize("content", ["{}", '["ok", ""]', '["a", "a"]', "not json"])
def test_invalid_out_of_scope_files_are_rejected(tmp_path, content):
    path = tmp_path / "oos.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(DatasetError):
        load_out_of_scope(path)


def test_missing_out_of_scope_file_is_a_dataset_error(tmp_path):
    with pytest.raises(DatasetError):
        load_out_of_scope(tmp_path / "missing.json")
