"""Service layer: the only place that knows about both documents and queries.

API routes stay thin (HTTP in/out); the graph stays pure (state in/out); this class wires them to the
store and handles validation that needs application state (unknown document ids, empty library)."""
from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Iterator

from app.config import Settings
from app.errors import AppError, DocumentNotFound, IngestionError, NoDocuments
from app.generation.llm import LLMClient
from app.ingestion.pipeline import ingest
from app.retrieval.embeddings import build_embedder
from app.retrieval.vector_store import VectorStore
from app.schemas import DocumentInfo, QueryRequest, QueryResponse, SkippedFile, UploadResult
from app.workflow.graph import Deps, build_graph

log = logging.getLogger(__name__)


class InvalidRequest(AppError):
    status_code, code = 400, "invalid_request"


class RAGService:
    def __init__(self, settings: Settings, embedder, store: VectorStore, llm: LLMClient):
        self.settings, self.embedder, self.store, self.llm = settings, embedder, store, llm
        self.graph = build_graph(Deps(settings, embedder, store, llm))

    @classmethod
    def from_settings(cls, settings: Settings, llm_transport=None) -> "RAGService":
        embedder = build_embedder(settings)
        store = VectorStore(settings.data_dir, embedder)
        return cls(settings, embedder, store, LLMClient(settings, transport=llm_transport))

    # ------------------------------------------------------------------ documents
    def add_documents(self, files: list[tuple[str, bytes]]) -> UploadResult:
        if not files:
            raise InvalidRequest("No files were uploaded.")
        if len(files) > self.settings.max_files_per_request:
            raise InvalidRequest(f"Too many files; the limit is {self.settings.max_files_per_request} per upload.")
        added: list[DocumentInfo] = []
        skipped: list[SkippedFile] = []
        for filename, data in files:
            try:
                doc = ingest(filename, data, self.settings.chunk_size, self.settings.chunk_overlap,
                             self.settings.max_upload_mb * 1_000_000)
                added.append(self.store.add(doc.doc_id, filename, doc.chunks, doc.parsed.n_pages, doc.parsed.n_chars))
            except IngestionError as exc:
                skipped.append(SkippedFile(filename=filename, reason=exc.message))
        return UploadResult(documents=added, skipped=skipped)

    def list_documents(self) -> list[DocumentInfo]:
        return self.store.list()

    def delete_document(self, doc_id: str) -> None:
        self.store.delete(doc_id)

    def health(self) -> dict:
        return {"status": "ok", "documents": len(self.store.list()), "embedder": self.embedder.id,
                "llm": self.llm.label}

    # ------------------------------------------------------------------ queries
    def _initial_state(self, req: QueryRequest) -> dict:
        if not self.store.list():
            raise NoDocuments("Upload at least one document before asking questions.")
        if req.document_ids is not None:
            if not req.document_ids:
                raise InvalidRequest("document_ids is empty; omit it to search all documents.")
            self.store.require(req.document_ids)
        return {"request": req, "attempt": 0, "warnings": [], "timings": []}

    def query(self, req: QueryRequest) -> QueryResponse:
        return self.graph.invoke(self._initial_state(req))["response"]

    def stream(self, req: QueryRequest) -> Iterator[dict]:
        """Yield events: step, context, token, reset, final | error.

        NOT a generator function itself: validation runs immediately when this is called, so bad requests
        fail as normal HTTP errors *before* the streaming response (and its 200 status) begins."""
        state = self._initial_state(req)
        return self._stream_events(state)

    def _stream_events(self, state: dict) -> Iterator[dict]:
        """Runs the graph in a worker thread and relays tokens through a queue so the HTTP response can
        start before the answer is complete."""
        events: queue.Queue = queue.Queue()
        done = object()

        def work() -> None:
            hooks = {"configurable": {"on_token": lambda t: events.put({"event": "token", "data": {"text": t}}),
                                      "on_reset": lambda: events.put({"event": "reset", "data": {}})}}
            try:
                for update in self.graph.stream(state, config=hooks, stream_mode="updates"):
                    for node, delta in update.items():
                        delta = delta or {}
                        timing = (delta.get("timings") or [None])[-1]
                        events.put({"event": "step", "data": {"node": node, "ms": timing.ms if timing else None}})
                        if node == "filter_context":
                            events.put({"event": "context", "data": {"chunks": [
                                {"marker": i, "filename": sc.chunk.filename, "page": sc.chunk.page,
                                 "section": sc.chunk.section, "score": round(sc.dense, 3), "snippet": sc.chunk.text[:200]}
                                for i, sc in enumerate(delta.get("context", []), start=1)]}})
                        if node == "finalize":
                            events.put({"event": "final", "data": delta["response"].model_dump(mode="json")})
            except AppError as exc:
                events.put({"event": "error", "data": {"error": exc.code, "detail": exc.message}})
            except Exception:
                log.exception("Unexpected error in streaming query")
                events.put({"event": "error", "data": {"error": "internal_error", "detail": "Something went wrong."}})
            finally:
                events.put(done)

        threading.Thread(target=work, daemon=True).start()
        while (item := events.get()) is not done:
            yield item
