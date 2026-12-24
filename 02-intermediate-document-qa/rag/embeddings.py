"""Step 3 - Embeddings: turn text into vectors so "similar meaning" becomes "close together".

* SentenceTransformerEmbedder (default): the all-MiniLM-L6-v2 model, 384 dimensions, runs locally on
  CPU, free, no API key. It understands synonyms ("car" ~ "automobile").
* HashingEmbedder (offline fallback): a hashed bag-of-words. No download needed, so tests and demos run
  anywhere, but it only matches shared WORDS, not meaning. The app tells you which one is active.

Both return L2-normalised float32 vectors, so cosine similarity = a plain dot product.
"""
from __future__ import annotations

import logging
import os

import numpy as np

log = logging.getLogger(__name__)
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class SentenceTransformerEmbedder:
    min_score = 0.20   # cosine below this ~ "unrelated" for MiniLM; tuned in experiments/chunk_size_eval.py

    def __init__(self, model_name: str = DEFAULT_MODEL):
        from sentence_transformers import SentenceTransformer
        self.model_name = model_name
        self.name = model_name.split("/")[-1]
        self._model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self._model.encode(texts, normalize_embeddings=True, batch_size=32,
                                             show_progress_bar=False), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class HashingEmbedder:
    min_score = 0.08   # lexical cosine scores are lower than semantic ones

    def __init__(self, n_features: int = 2048):
        from sklearn.feature_extraction.text import HashingVectorizer
        self.name = "hashing-bow (offline fallback)"
        self._vec = HashingVectorizer(n_features=n_features, alternate_sign=False, norm="l2",
                                      stop_words="english", ngram_range=(1, 2))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._vec.transform(texts).toarray().astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


def get_embedder(backend: str | None = None):
    """backend: 'auto' (default) | 'sentence-transformers' | 'hashing'  (env EMBEDDING_BACKEND)."""
    backend = (backend or os.getenv("EMBEDDING_BACKEND", "auto")).lower()
    if backend == "hashing":
        return HashingEmbedder()
    try:
        return SentenceTransformerEmbedder(os.getenv("EMBEDDING_MODEL", DEFAULT_MODEL))
    except Exception as exc:  # not installed, or model could not be downloaded
        if backend == "sentence-transformers":
            raise
        log.warning("sentence-transformers unavailable (%s); using the hashing fallback.", type(exc).__name__)
        return HashingEmbedder()
