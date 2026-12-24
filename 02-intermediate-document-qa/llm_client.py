"""LLM API client for StudyMate (Beginner level).

One small class that talks to an LLM over plain HTTPS (httpx). It supports:

* ``openai``    - any OpenAI-compatible chat endpoint (OpenAI, Groq, Gemini's
                  OpenAI-compatible endpoint, OpenRouter, Ollama, ...)
* ``anthropic`` - Anthropic's Messages API
* ``mock``      - offline demo mode (no key needed) so the UI can be tried and tested

Everything is configured through environment variables (see ``.env.example``).
All failures are converted into ``LLMError`` with a message that is safe to show
to the end user - the UI never has to deal with raw HTTP errors.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx

from mock_llm import mock_generate

RETRY_STATUS = {429, 500, 502, 503, 504}
MAX_RETRY_WAIT = 20.0  # never make the user wait longer than this for one retry
DEFAULT_BASE_URL = "https://api.openai.com/v1"
BAD_KEY = "The API key was rejected. Check LLM_API_KEY in your .env file."
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "host.docker.internal"}


def is_local(url: str) -> bool:
    """Local servers such as Ollama need no API key."""
    return (urlparse(url).hostname or "") in LOCAL_HOSTS


class LLMError(Exception):
    """An AI-service failure with a user-friendly message."""


@dataclass
class LLMConfig:
    provider: str = "mock"          # openai | anthropic | mock
    api_key: str = ""
    model: str = ""
    base_url: str = DEFAULT_BASE_URL
    timeout: float = 60.0           # seconds per request
    max_retries: int = 2            # extra attempts on timeouts / 429 / 5xx
    retry_backoff: float = 1.0      # seconds, doubled after every failed attempt
    temperature: float = 0.3        # OpenAI-compatible APIs only; Claude models no longer accept it
    max_tokens: int = 8000          # Anthropic only. An upper limit, and "thinking" counts towards it

    @classmethod
    def from_env(cls) -> "LLMConfig":
        api_key = os.getenv("LLM_API_KEY", "").strip()
        base_url = os.getenv("LLM_BASE_URL", "").strip() or DEFAULT_BASE_URL
        provider = os.getenv("LLM_PROVIDER", "").strip().lower()
        if not provider:  # auto: use a real model only when there is a key (or a local server)
            if api_key.startswith("sk-ant-"):
                provider = "anthropic"
            else:
                provider = "openai" if api_key or is_local(base_url) else "mock"
        model = os.getenv("LLM_MODEL", "").strip()
        if provider == "anthropic" and not model:
            model = "claude-sonnet-5-5"
        return cls(
            provider=provider,
            api_key=api_key,
            model=model,
            base_url=base_url,
        )


class LLMClient:
    def __init__(self, config: LLMConfig | None = None, transport: httpx.BaseTransport | None = None):
        self.config = config or LLMConfig.from_env()
        self._transport = transport  # lets tests inject a fake HTTP layer
        self._send_temperature = True  # switched off if the chosen model turns out to reject it

    @property
    def is_mock(self) -> bool:
        return self.config.provider == "mock"

    @property
    def label(self) -> str:
        c = self.config
        return "Demo mode (no API key)" if self.is_mock else f"{c.provider} / {c.model or '(LLM_MODEL not set)'}"

    # ------------------------------------------------------------------ public
    def generate(self, system: str, user: str) -> str:
        """Send one system+user prompt and return the model's text."""
        c = self.config
        if c.provider == "mock":
            return mock_generate(system, user)
        if not c.api_key and not (c.provider == "openai" and is_local(c.base_url)):
            raise LLMError("No API key found. Add LLM_API_KEY to your .env file, "
                           "or set LLM_PROVIDER=mock to use demo mode.")
        if not c.model:
            raise LLMError("No model selected. Set LLM_MODEL in your .env file.")

        if c.provider == "anthropic":
            url = "https://api.anthropic.com/v1/messages"
            headers = {"x-api-key": c.api_key, "anthropic-version": "2023-06-01",
                       "content-type": "application/json"}
            # No "temperature": current Claude models answer HTTP 400 if it is changed.
            body = {"model": c.model, "max_tokens": c.max_tokens,
                    "system": system, "messages": [{"role": "user", "content": user}]}
        elif c.provider == "openai":
            url = c.base_url.rstrip("/") + "/chat/completions"
            headers = {"Content-Type": "application/json"}
            if c.api_key:
                headers["Authorization"] = f"Bearer {c.api_key}"
            body = {"model": c.model,
                    "messages": [{"role": "system", "content": system},
                                 {"role": "user", "content": user}]}
            if self._send_temperature:
                body["temperature"] = c.temperature
        else:
            raise LLMError(f"Unknown LLM_PROVIDER '{c.provider}'. Use openai, anthropic or mock.")

        data = self._post(url, headers, body)
        text = self._extract_text(data)
        if not text:
            raise LLMError("The model returned an empty answer. Try rephrasing or shortening your input.")
        return text

    # ---------------------------------------------------------------- internals
    def _post(self, url: str, headers: dict, body: dict) -> dict:
        c = self.config
        problem = "The AI service did not respond."
        for attempt in range(c.max_retries + 1):
            wait = c.retry_backoff * (2 ** attempt)
            try:
                with httpx.Client(timeout=c.timeout, transport=self._transport) as http:
                    resp = http.post(url, headers=headers, json=body)
            except httpx.TimeoutException:
                problem = "The AI service took too long to respond."
            except httpx.HTTPError as exc:
                problem = f"Could not reach the AI service ({type(exc).__name__}). Check your internet connection."
            else:
                if resp.status_code == 200:
                    try:
                        return resp.json()
                    except ValueError:
                        raise LLMError("The AI service sent a response that could not be read.") from None
                if resp.status_code in (401, 403):
                    raise LLMError(BAD_KEY)
                if resp.status_code == 404:
                    raise LLMError("Model or endpoint not found. Check LLM_MODEL and LLM_BASE_URL.")
                if resp.status_code in (400, 413, 422):
                    detail = _error_detail(resp)
                    if "api key" in detail.lower():      # Gemini answers 400, not 401, to a bad key
                        raise LLMError(BAD_KEY)
                    if "temperature" in body and "temperature" in detail.lower():
                        # Some reasoning models only allow the default: drop the setting and ask again.
                        self._send_temperature = False
                        return self._post(url, headers, {k: v for k, v in body.items() if k != "temperature"})
                    raise LLMError(f"The AI service rejected the request: {detail}")
                if resp.status_code in RETRY_STATUS:
                    problem = ("The AI service is rate-limiting requests." if resp.status_code == 429
                               else f"The AI service is having trouble (HTTP {resp.status_code}).")
                    wait = max(wait, _retry_after(resp))
                else:
                    raise LLMError(f"Unexpected reply from the AI service (HTTP {resp.status_code}).")
            if attempt < c.max_retries:
                time.sleep(wait)
        raise LLMError(f"{problem} Please wait a moment and try again.")

    def _extract_text(self, data: dict) -> str:
        try:
            if self.config.provider == "anthropic":
                parts = [b.get("text", "") for b in data["content"] if b.get("type") == "text"]
                return "".join(parts).strip()
            return (data["choices"][0]["message"]["content"] or "").strip()
        except (KeyError, IndexError, TypeError, AttributeError):
            raise LLMError("The AI service replied in an unexpected format.") from None


def _retry_after(resp: httpx.Response) -> float:
    """Seconds the service asked us to wait (Retry-After header), capped; 0 if it did not say."""
    try:
        return min(max(float(resp.headers.get("retry-after", 0)), 0.0), MAX_RETRY_WAIT)
    except ValueError:
        return 0.0


def _error_detail(resp: httpx.Response) -> str:
    try:
        data = resp.json()
        if isinstance(data, list):          # Gemini wraps its error object in a list
            data = data[0] if data else {}
        err = data.get("error", {})
        msg = err.get("message") if isinstance(err, dict) else str(err)
        if msg:
            return msg[:300]
    except (ValueError, AttributeError):
        pass
    return resp.text[:200] or f"HTTP {resp.status_code}"
