"""Embedding backends behind one interface (``id``, ``dim``, ``embed_documents``, ``embed_query``).

* SentenceTransformerEmbedder - local semantic model (default all-MiniLM-L6-v2, 384-d). Understands synonyms.
* HashingEmbedder - stateless hashed bag-of-words. Needs no download, so CI, tests and offline demos work;
  matches shared words only. ``id`` is stored with every index so a backend switch triggers re-embedding
  instead of silently mixing incompatible vectors.

Vectors are L2-normalised float32, so inner product == cosine similarity.
"""
from __future__ import annotations

import logging

import numpy as np

from app.config import Settings

log = logging.getLogger(__name__)


class SentenceTransformerEmbedder:
    min_relevance = 0.20        # cosine below this ~ unrelated for MiniLM; tuned in experiments/tune_retrieval.py
    strong_score = 0.60         # cosine at/above this ~ "clearly relevant" (used for confidence)

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer
        self._model = SentenceTransformer(model_name)
        self.id = f"st:{model_name.split('/')[-1]}"
        # newer sentence-transformers versions renamed this method; support both names
        dimension = getattr(self._model, "get_embedding_dimension", None) or self._model.get_sentence_embedding_dimension
        self.dim = int(dimension())

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.ascontiguousarray(self._model.encode(texts, normalize_embeddings=True, batch_size=32,
                                                       show_progress_bar=False), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class HashingEmbedder:
    min_relevance = 0.08
    strong_score = 0.35

    def __init__(self, n_features: int = 2048):
        from sklearn.feature_extraction.text import HashingVectorizer
        self.id = f"hashing:{n_features}"
        self.dim = n_features
        self._vec = HashingVectorizer(n_features=n_features, alternate_sign=False, norm="l2",
                                      stop_words="english", ngram_range=(1, 2))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.ascontiguousarray(self._vec.transform(texts).toarray(), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


def build_embedder(settings: Settings):
    if settings.embedding_backend == "hashing":
        return HashingEmbedder()
    try:
        return SentenceTransformerEmbedder(settings.embedding_model)
    except Exception as exc:
        if settings.embedding_backend == "sentence-transformers":
            raise
        log.warning("sentence-transformers unavailable (%s); falling back to hashing embeddings.", type(exc).__name__)
        return HashingEmbedder()
