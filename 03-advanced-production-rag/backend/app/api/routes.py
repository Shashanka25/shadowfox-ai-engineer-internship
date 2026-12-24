"""HTTP layer: thin handlers that translate HTTP <-> service calls. All logic lives in the service."""
from __future__ import annotations

import json
from collections.abc import Iterator

from fastapi import APIRouter, File, Request, UploadFile
from fastapi.responses import StreamingResponse

from app.schemas import DocumentInfo, QueryRequest, QueryResponse, SkippedFile, UploadResult
from app.services.rag_service import RAGService

router = APIRouter()


def svc(request: Request) -> RAGService:
    return request.app.state.service


@router.get("/health", tags=["system"])
def health(request: Request) -> dict:
    return svc(request).health()


@router.post("/documents", response_model=UploadResult, tags=["documents"])
def upload_documents(request: Request, files: list[UploadFile] = File(...)) -> UploadResult:
    service = svc(request)
    limit = service.settings.max_upload_mb * 1_000_000
    payload, too_big = [], []
    for f in files:
        data = f.file.read(limit + 1)                  # never read more than limit+1 bytes into memory
        if len(data) > limit:
            too_big.append(SkippedFile(filename=f.filename or "unnamed",
                                       reason=f"File is larger than the {service.settings.max_upload_mb} MB limit."))
        else:
            payload.append((f.filename or "unnamed", data))
    result = service.add_documents(payload) if payload else UploadResult(documents=[])
    result.skipped += too_big
    return result


@router.get("/documents", response_model=list[DocumentInfo], tags=["documents"])
def list_documents(request: Request) -> list[DocumentInfo]:
    return svc(request).list_documents()


@router.delete("/documents/{doc_id}", status_code=204, tags=["documents"])
def delete_document(doc_id: str, request: Request) -> None:
    svc(request).delete_document(doc_id)


@router.post("/query", response_model=QueryResponse, tags=["query"])
def query(body: QueryRequest, request: Request) -> QueryResponse:
    return svc(request).query(body)


@router.post("/query/stream", tags=["query"],
             response_description="Server-sent events: step, context, token, reset, final, error")
def query_stream(body: QueryRequest, request: Request) -> StreamingResponse:
    events = svc(request).stream(body)                 # validation errors raise here, as normal HTTP errors

    def sse() -> Iterator[str]:
        for item in events:
            yield f"event: {item['event']}\ndata: {json.dumps(item['data'])}\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
