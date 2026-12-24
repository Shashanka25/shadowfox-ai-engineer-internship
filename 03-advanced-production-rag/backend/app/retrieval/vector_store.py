"""FAISS-backed, document-scoped vector store with on-disk persistence.

Layout:  <data_dir>/docs/<doc_id>/{meta.json, chunks.json, index.faiss}

* One exact inner-product index (IndexFlatIP) PER DOCUMENT. "Search only these documents" is then just
  "search these indexes and merge the scores" - precise scoping with no metadata filtering tricks, and
  deleting a document is deleting a folder.
* On start-up every document is reloaded. If its stored embedder id differs from the current one the
  vectors are rebuilt from the saved chunks, so switching embedding models can never corrupt search.
"""
from __future__ import annotations

import json
import logging
import shutil
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np

from app.errors import DocumentNotFound
from app.ingestion.chunking import Chunk
from app.schemas import DocumentInfo

log = logging.getLogger(__name__)


@dataclass
class _Entry:
    info: DocumentInfo
    chunks: list[Chunk]
    index: faiss.Index


class VectorStore:
    def __init__(self, data_dir: Path, embedder):
        self.root = Path(data_dir) / "docs"
        self.root.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self._lock = threading.RLock()
        self._docs: dict[str, _Entry] = {}
        self._load_all()

    # ------------------------------------------------------------------ writes
    def add(self, doc_id: str, filename: str, chunks: list[Chunk], n_pages: int | None, n_chars: int) -> DocumentInfo:
        with self._lock:
            if doc_id in self._docs:                         # same content uploaded again
                return self._docs[doc_id].info
            index = self._build_index(chunks)
            info = DocumentInfo(doc_id=doc_id, filename=filename, n_chunks=len(chunks), n_pages=n_pages,
                                n_chars=n_chars, embedder=self.embedder.id,
                                created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
            self._persist(_Entry(info, chunks, index))
            self._docs[doc_id] = _Entry(info, chunks, index)
            return info

    def delete(self, doc_id: str) -> None:
        with self._lock:
            if doc_id not in self._docs:
                raise DocumentNotFound(f"No document with id '{doc_id}'.")
            del self._docs[doc_id]
            shutil.rmtree(self.root / doc_id, ignore_errors=True)

    # ------------------------------------------------------------------ reads
    def list(self) -> list[DocumentInfo]:
        with self._lock:
            return sorted((e.info for e in self._docs.values()), key=lambda i: i.created_at)

    def require(self, doc_ids: list[str]) -> None:
        missing = [d for d in doc_ids if d not in self._docs]
        if missing:
            raise DocumentNotFound(f"Unknown document id(s): {', '.join(missing)}")

    def search(self, query_vec: np.ndarray, doc_ids: list[str] | None, k: int) -> list[tuple[Chunk, float]]:
        """Top-k (chunk, cosine) over the chosen documents (all if None), best first."""
        with self._lock:
            entries = [self._docs[d] for d in (doc_ids if doc_ids is not None else list(self._docs))]
            q = np.ascontiguousarray(query_vec.reshape(1, -1), dtype=np.float32)
            hits: list[tuple[Chunk, float]] = []
            for entry in entries:
                scores, ids = entry.index.search(q, min(k, entry.index.ntotal))
                hits += [(entry.chunks[i], float(s)) for s, i in zip(scores[0], ids[0]) if i >= 0]
        return sorted(hits, key=lambda h: h[1], reverse=True)[:k]

    # ------------------------------------------------------------------ internals
    def _build_index(self, chunks: list[Chunk]) -> faiss.Index:
        vectors = self.embedder.embed_documents([c.embed_text for c in chunks])
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        return index

    def _persist(self, entry: _Entry) -> None:
        folder = self.root / entry.info.doc_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "chunks.json").write_text(json.dumps([c.to_json() for c in entry.chunks]), encoding="utf-8")
        faiss.write_index(entry.index, str(folder / "index.faiss"))
        (folder / "meta.json").write_text(entry.info.model_dump_json(), encoding="utf-8")   # written last = "commit"

    def _load_all(self) -> None:
        for folder in sorted(p for p in self.root.iterdir() if p.is_dir()):
            try:
                info = DocumentInfo.model_validate_json((folder / "meta.json").read_text(encoding="utf-8"))
                chunks = [Chunk(**c) for c in json.loads((folder / "chunks.json").read_text(encoding="utf-8"))]
                if info.embedder == self.embedder.id and (folder / "index.faiss").exists():
                    index = faiss.read_index(str(folder / "index.faiss"))
                else:
                    log.info("Re-embedding '%s' (%s -> %s)", info.filename, info.embedder, self.embedder.id)
                    index = self._build_index(chunks)
                    info = info.model_copy(update={"embedder": self.embedder.id})
                    self._persist(_Entry(info, chunks, index))
                self._docs[info.doc_id] = _Entry(info, chunks, index)
            except Exception as exc:       # one broken folder must not stop the service from starting
                log.warning("Skipping unreadable document folder %s (%s)", folder.name, type(exc).__name__)
