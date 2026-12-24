"""Typed request / response models (Pydantic v2).

These are the contract between frontend and backend AND the validation layer: FastAPI rejects a
malformed request with HTTP 422 before any of our code runs, and every response is validated on
the way out, so the Streamlit client can rely on the shape.
"""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    document_ids: list[str] | None = Field(default=None, description="Restrict search to these documents (None = all)")
    top_k: int = Field(default=5, ge=1, le=10, description="Chunks passed to the model as context")
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)
    rewrite_query: bool = True

    @field_validator("question")
    @classmethod
    def _question_has_words(cls, v: str) -> str:
        v = v.strip()
        if not re.search(r"\w", v):
            raise ValueError("question must contain some words")
        return v


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    n_chunks: int
    n_pages: int | None = None
    n_chars: int
    embedder: str
    created_at: str


class SkippedFile(BaseModel):
    filename: str
    reason: str


class UploadResult(BaseModel):
    documents: list[DocumentInfo]
    skipped: list[SkippedFile] = []


class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    filename: str
    page: int | None = None
    section: str | None = None
    text: str
    dense_score: float
    lexical_score: float
    rerank_score: float
    used_in_context: bool = False


class Citation(BaseModel):
    marker: int
    chunk_id: str
    filename: str
    page: int | None = None
    section: str | None = None
    snippet: str


class GroundednessReport(BaseModel):
    score: float = Field(ge=0, le=1)
    method: Literal["lexical", "lexical+llm"] = "lexical"
    total_sentences: int
    supported_sentences: int
    unsupported: list[str] = []
    invalid_citations: list[int] = []
    uncited_sentences: int = 0


class StepTiming(BaseModel):
    step: str
    ms: float


class QueryResponse(BaseModel):
    question: str
    rewritten_query: str
    answer: str
    answered: bool
    citations: list[Citation] = []
    retrieved_chunks: list[RetrievedChunk] = []
    confidence: float = Field(ge=0, le=1)
    confidence_label: Literal["high", "medium", "low"]
    groundedness: GroundednessReport | None = None
    warnings: list[str] = []
    attempts: int = 0
    timings: list[StepTiming] = []


class ErrorResponse(BaseModel):
    error: str
    detail: str
