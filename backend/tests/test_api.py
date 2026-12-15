import json

from app.generation import GenerationError
from app.ingestion import Chunk, InvalidPDFError
from app.main import unique_sources
from app.rag import Answer, NoTextExtractedError

PDF = ("files", ("manual.pdf", b"%PDF-fake", "application/pdf"))


# --- GET /status ---


def test_status_is_empty_without_documents(client):
    response = client.get("/status")

    assert response.status_code == 200
    assert response.json() == {"status": "empty", "indexed_chunks": 0}


def test_status_is_ready_when_there_are_indexed_chunks(client, rag):
    rag.indexed_chunks = 12

    assert client.get("/status").json() == {"status": "ready", "indexed_chunks": 12}


# --- POST /upload ---


def test_upload_indexes_every_file_and_reports_the_result(client, rag):
    other = ("files", ("guia.pdf", b"%PDF-other", "application/pdf"))

    response = client.post("/upload", files=[PDF, other])

    assert response.status_code == 200
    assert response.json() == {"indexed_documents": ["manual.pdf", "guia.pdf"], "indexed_chunks": 7}
    assert rag.indexed_documents == [("manual.pdf", b"%PDF-fake"), ("guia.pdf", b"%PDF-other")]


def test_upload_without_files_is_rejected(client):
    assert client.post("/upload").status_code == 422


def test_upload_of_an_invalid_pdf_is_a_400_that_names_the_file(client, rag):
    rag.error = InvalidPDFError("roto.pdf")

    response = client.post("/upload", files=[PDF])

    assert response.status_code == 400
    assert "roto.pdf" in response.json()["detail"]


def test_upload_of_pdfs_without_text_is_a_400(client, rag):
    rag.error = NoTextExtractedError("no text")

    response = client.post("/upload", files=[PDF])

    assert response.status_code == 400


# --- POST /query ---


def test_query_returns_the_answer_with_its_sources(client, rag):
    rag.indexed_chunks = 3
    rag.answer_result = Answer(text="450 horas", context=[Chunk("t", "manual.pdf", 2)])

    response = client.post("/query", json={"question": "¿Cada cuánto?"})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "450 horas",
        "sources": [{"document": "manual.pdf", "page": 2}],
    }
    assert rag.questions == ["¿Cada cuánto?"]


def test_query_without_indexed_documents_is_a_400_and_does_not_call_the_model(client, rag):
    response = client.post("/query", json={"question": "hola"})

    assert response.status_code == 400
    assert rag.questions == []


def test_query_with_an_empty_question_is_a_422(client, rag):
    rag.indexed_chunks = 3

    assert client.post("/query", json={"question": ""}).status_code == 422
    assert client.post("/query", json={}).status_code == 422


def test_query_is_a_503_when_the_language_model_is_unavailable(client, rag):
    rag.indexed_chunks = 3
    rag.error = GenerationError("ollama down")

    response = client.post("/query", json={"question": "hola"})

    assert response.status_code == 503
    assert "Ollama" in response.json()["detail"]


def test_unique_sources_removes_duplicates_and_keeps_retrieval_order():
    chunks = [
        Chunk("a", "b.pdf", 5),
        Chunk("b", "a.pdf", 1),
        Chunk("c", "b.pdf", 5),
        Chunk("d", "b.pdf", 6),
    ]

    assert [(s.document, s.page) for s in unique_sources(chunks)] == [
        ("b.pdf", 5),
        ("a.pdf", 1),
        ("b.pdf", 6),
    ]


# --- POST /feedback ---

FEEDBACK = {
    "question": "¿Qué es la ñ?",
    "answer": "Una letra",
    "sources": [{"document": "a.pdf", "page": 2}],
    "rating": 1,
}


def test_feedback_is_appended_as_one_json_line_per_request(client, feedback_log):
    first = client.post("/feedback", json=FEEDBACK)
    second = client.post("/feedback", json={**FEEDBACK, "rating": 0})

    assert first.status_code == second.status_code == 204
    records = [json.loads(line) for line in feedback_log.read_text(encoding="utf-8").splitlines()]
    assert [record["rating"] for record in records] == [1, 0]
    assert records[0]["question"] == "¿Qué es la ñ?"
    assert records[0]["sources"] == [{"document": "a.pdf", "page": 2}]
    assert "timestamp" in records[0]


def test_feedback_keeps_accents_readable_in_the_log(client, feedback_log):
    client.post("/feedback", json=FEEDBACK)

    assert "¿Qué es la ñ?" in feedback_log.read_text(encoding="utf-8")


def test_feedback_with_an_invalid_rating_is_rejected_and_not_logged(client, feedback_log):
    response = client.post("/feedback", json={**FEEDBACK, "rating": 5})

    assert response.status_code == 422
    assert not feedback_log.exists()
