"""Retrieval improvement: hybrid reranking.

Dense vectors are great at meaning but can miss exact terms (names, numbers, acronyms); keyword
scoring is the opposite. We pull a wide candidate set (retrieve_k, default 20) from FAISS, score the
candidates with BM25 against the query, and fuse:

    rerank = dense_weight * dense_cosine + (1 - dense_weight) * (bm25 / max_bm25_in_candidates)

so a chunk containing the exact rare term the user typed is promoted, while meaning still dominates.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from app.ingestion.chunking import Chunk
from app.utils.text import content_tokens


@dataclass
class ScoredChunk:
    chunk: Chunk
    dense: float
    lexical: float = 0.0
    rerank: float = 0.0


def bm25(query_tokens: list[str], docs_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75) -> list[float]:
    n = len(docs_tokens)
    if n == 0:
        return []
    avg_len = sum(len(d) for d in docs_tokens) / n or 1.0
    df = Counter(t for d in docs_tokens for t in set(d))
    scores = []
    for d in docs_tokens:
        tf = Counter(d)
        score = 0.0
        for t in set(query_tokens):
            if t not in tf:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            score += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / avg_len))
        scores.append(score)
    return scores


def hybrid_rerank(query: str, candidates: list[ScoredChunk], dense_weight: float) -> list[ScoredChunk]:
    if not candidates:
        return []
    raw = bm25(content_tokens(query), [content_tokens(c.chunk.embed_text) for c in candidates])   # incl. heading path
    top = max(raw) or 1.0
    for cand, score in zip(candidates, raw):
        cand.lexical = score / top
        cand.rerank = dense_weight * cand.dense + (1 - dense_weight) * cand.lexical
    return sorted(candidates, key=lambda c: c.rerank, reverse=True)
