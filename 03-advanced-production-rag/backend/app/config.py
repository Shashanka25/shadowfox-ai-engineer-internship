"""Central, typed configuration. Every value can be overridden by an environment variable
(e.g. CHUNK_SIZE=1000) or a .env file - no code changes needed between laptop and Docker."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


DEFAULT_LLM_BASE_URL = "https://api.openai.com/v1"
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "host.docker.internal"}


# Looked for in the repository root, the project folder and backend/ (the most specific one wins).
ENV_FILES = tuple(folder / ".env" for folder in reversed(Path(__file__).resolve().parents[1:4]))


class Settings(BaseSettings):
    # env_ignore_empty: "LLM_API_KEY=" in a freshly copied .env.example means "not set", not "set to nothing"
    model_config = SettingsConfigDict(env_file=ENV_FILES, env_ignore_empty=True, extra="ignore")

    data_dir: Path = Path("./data")

    # --- LLM (provider: openai-compatible | anthropic | mock; empty = auto) -------------
    llm_provider: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    llm_base_url: str = DEFAULT_LLM_BASE_URL
    llm_timeout: float = 60.0
    llm_max_retries: int = 2
    llm_retry_backoff: float = 1.0
    llm_temperature: float = 0.1                   # OpenAI-compatible APIs only; Claude models no longer accept it
    llm_max_tokens: int = 8000                     # Anthropic only. An upper limit; "thinking" counts towards it

    # --- embeddings ------------------------------------------------------------------
    embedding_backend: Literal["auto", "sentence-transformers", "hashing"] = "auto"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # --- ingestion -------------------------------------------------------------------
    chunk_size: int = Field(900, ge=200, le=4000)
    chunk_overlap: int = Field(150, ge=0)
    max_upload_mb: int = Field(20, ge=1)
    max_files_per_request: int = Field(10, ge=1)

    # --- retrieval -------------------------------------------------------------------
    retrieve_k: int = Field(20, ge=1, le=100)      # candidates pulled from FAISS
    dense_weight: float = Field(0.8, ge=0, le=1)   # rerank = w*dense + (1-w)*bm25; see experiments/
    min_relevance: float | None = None             # None = use the embedder's own default
    context_char_budget: int = 6000

    # --- generation / verification -----------------------------------------------------
    groundedness_threshold: float = Field(0.5, ge=0, le=1)
    max_regenerations: int = Field(1, ge=0, le=3)
    llm_groundedness_check: bool = False           # extra LLM "judge" call (slower, costs tokens)
    query_rewrite_max_chars: int = 300

    cors_origins: list[str] = ["*"]

    @property
    def resolved_provider(self) -> str:
        if self.llm_provider:
            return self.llm_provider.lower()
        if self.llm_api_key.startswith("sk-ant-"):
            return "anthropic"
        return "openai" if self.llm_api_key or self.llm_is_local else "mock"

    @property
    def llm_is_local(self) -> bool:
        """Local servers such as Ollama need no API key."""
        return (urlparse(self.llm_base_url).hostname or "") in LOCAL_HOSTS


@lru_cache
def get_settings() -> Settings:
    return Settings()
