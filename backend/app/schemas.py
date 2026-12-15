"""Request and response models of the HTTP API."""

from typing import Literal

from pydantic import BaseModel, Field


class Source(BaseModel):
    document: str
    page: int


class StatusResponse(BaseModel):
    status: Literal["ready", "empty"]
    indexed_chunks: int


class UploadResponse(BaseModel):
    indexed_documents: list[str]
    indexed_chunks: int


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)


class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]


class FeedbackRequest(BaseModel):
    question: str
    answer: str
    sources: list[Source]
    rating: Literal[0, 1] = Field(description="1 = useful answer, 0 = not useful")
