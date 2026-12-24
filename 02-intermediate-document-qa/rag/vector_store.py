"""Step 4 - Vector search: find the chunks closest to the question.

A brute-force cosine search: score = chunk_matrix @ query_vector, then take the top-k.
For the few thousand chunks a student upload produces, this is exact and takes milliseconds,
so no index structure is needed. (The advanced project swaps this for a FAISS index.)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rag.chunking import Chunk


@dataclass(frozen=True)
class SearchHit:
    rank: int
    score: float
    chunk: Chunk


class VectorStore:
    def __init__(self, embedder):
        self.embedder = embedder
        self.chunks: list[Chunk] = []
        self.matrix = np.zeros((0, 1), dtype=np.float32)

    def build(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("No chunks to index.")
        self.chunks = list(chunks)
        self.matrix = self.embedder.embed_documents([c.text for c in chunks])

    def search(self, query: str, k: int = 4) -> list[SearchHit]:
        if not self.chunks:
            return []
        scores = self.matrix @ self.embedder.embed_query(query)
        order = np.argsort(-scores)[:k]
        return [SearchHit(rank=i + 1, score=float(scores[j]), chunk=self.chunks[j]) for i, j in enumerate(order)]
