"""HTTP API: document upload, question answering and user feedback.

Error details are in Spanish because the frontend shows them to the user as they are.
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile, status

from app.config import Settings, get_settings
from app.feedback import append_feedback
from app.generation import GenerationError
from app.ingestion import Chunk, InvalidPDFError
from app.rag import NoTextExtractedError, RAGService
from app.schemas import (
    FeedbackRequest,
    QueryRequest,
    QueryResponse,
    Source,
    StatusResponse,
    UploadResponse,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.rag = RAGService(get_settings())
    yield


app = FastAPI(title="RAG Document Assistant", version="3.0.0", lifespan=lifespan)


def get_rag_service(request: Request) -> RAGService:
    return request.app.state.rag


RAGServiceDep = Annotated[RAGService, Depends(get_rag_service)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


def unique_sources(chunks: list[Chunk]) -> list[Source]:
    """The distinct (document, page) pairs of ``chunks``, in retrieval order."""
    pairs = dict.fromkeys((chunk.source, chunk.page) for chunk in chunks)
    return [Source(document=document, page=page) for document, page in pairs]


@app.get("/status")
def get_status(rag: RAGServiceDep) -> StatusResponse:
    indexed_chunks = rag.indexed_chunks
    return StatusResponse(
        status="ready" if indexed_chunks else "empty", indexed_chunks=indexed_chunks
    )


@app.post("/upload")
def upload_documents(
    files: Annotated[list[UploadFile], File()], rag: RAGServiceDep
) -> UploadResponse:
    """Replace the current knowledge base with the uploaded PDFs."""
    documents = [(file.filename or "documento.pdf", file.file.read()) for file in files]
    try:
        indexed_chunks = rag.index(documents)
    except InvalidPDFError as exc:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, f"'{exc.filename}' no es un PDF válido."
        ) from exc
    except NoTextExtractedError as exc:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, "No se pudo extraer texto legible de los PDFs."
        ) from exc

    return UploadResponse(
        indexed_documents=[filename for filename, _ in documents],
        indexed_chunks=indexed_chunks,
    )


@app.post("/query")
def query(request: QueryRequest, rag: RAGServiceDep) -> QueryResponse:
    if rag.indexed_chunks == 0:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, "No hay documentos activos. Sube al menos un PDF primero."
        )
    try:
        answer = rag.answer(request.question)
    except GenerationError as exc:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "El modelo de lenguaje no está disponible. Comprueba que Ollama está en ejecución.",
        ) from exc

    return QueryResponse(answer=answer.text, sources=unique_sources(answer.context))


@app.post("/feedback", status_code=status.HTTP_204_NO_CONTENT)
def register_feedback(feedback: FeedbackRequest, settings: SettingsDep) -> None:
    append_feedback(settings.feedback_log_path, feedback)
