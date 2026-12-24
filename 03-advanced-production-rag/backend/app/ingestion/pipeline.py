"""Ingestion pipeline: validate -> parse -> chunk. (Embedding + indexing happen in the vector store,
so ingestion has no dependency on retrieval - a deliberate separation of responsibilities.)"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

from app.errors import IngestionError
from app.ingestion.chunking import Chunk, chunk_document
from app.ingestion.parsers import ParsedDocument, parse_document


@dataclass
class IngestedDocument:
    doc_id: str
    parsed: ParsedDocument
    chunks: list[Chunk]


def ingest(filename: str, data: bytes, chunk_size: int, overlap: int, max_bytes: int) -> IngestedDocument:
    if len(data) > max_bytes:
        raise IngestionError(f"'{filename}' is {len(data) / 1e6:.1f} MB; the limit is {max_bytes // 1_000_000} MB.")
    parsed = parse_document(filename, data)
    # Content hash as id: uploading the same file twice is idempotent instead of duplicating chunks.
    doc_id = hashlib.sha256(data).hexdigest()[:12]
    chunks = chunk_document(parsed, doc_id, chunk_size, overlap)
    if not chunks:
        raise IngestionError(f"'{filename}' produced no usable text chunks.")
    return IngestedDocument(doc_id, parsed, chunks)
