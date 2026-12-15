"""HTTP client for the RAG backend API."""

import os
from typing import Any

import requests

API_URL = os.getenv("API_URL", "http://localhost:8000")

# Indexing and generation run on CPU and can take minutes on large documents.
UPLOAD_TIMEOUT_S = 600
QUERY_TIMEOUT_S = 180
DEFAULT_TIMEOUT_S = 10


class BackendError(Exception):
    """The backend is unreachable or rejected the request. The message is shown to the user."""


def _request(method: str, path: str, timeout: float, **kwargs: Any) -> requests.Response:
    try:
        response = requests.request(method, f"{API_URL}{path}", timeout=timeout, **kwargs)
    except requests.ConnectionError as exc:
        raise BackendError(
            "No se pudo contactar con la API. Verifica que el backend esté activo."
        ) from exc
    except requests.Timeout as exc:
        raise BackendError("La API tardó demasiado en responder.") from exc

    if not response.ok:
        raise BackendError(_error_message(response))
    return response


def _error_message(response: requests.Response) -> str:
    try:
        detail = response.json()["detail"]
    except (ValueError, KeyError, TypeError):
        detail = None
    return detail if isinstance(detail, str) else f"Error {response.status_code} en la API."


def get_indexed_chunks() -> int:
    """Number of chunks in the backend's knowledge base; 0 if the backend is unreachable."""
    try:
        return _request("GET", "/status", DEFAULT_TIMEOUT_S).json()["indexed_chunks"]
    except BackendError:
        return 0


def upload_documents(files: list[tuple[str, bytes]]) -> dict[str, Any]:
    """Replace the knowledge base with the given ``(filename, pdf_bytes)`` files."""
    payload = [("files", (name, data, "application/pdf")) for name, data in files]
    return _request("POST", "/upload", UPLOAD_TIMEOUT_S, files=payload).json()


def ask(question: str) -> dict[str, Any]:
    return _request("POST", "/query", QUERY_TIMEOUT_S, json={"question": question}).json()


def send_feedback(question: str, answer: str, sources: list[dict], rating: int) -> None:
    _request(
        "POST",
        "/feedback",
        DEFAULT_TIMEOUT_S,
        json={"question": question, "answer": answer, "sources": sources, "rating": rating},
    )
