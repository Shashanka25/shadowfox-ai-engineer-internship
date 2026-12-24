"""Provider-agnostic LLM client with retries and token streaming (httpx only, no vendor SDKs).

providers: ``openai`` (any OpenAI-compatible endpoint), ``anthropic`` (Messages API), ``mock`` (offline).
Every failure surfaces as LLMUnavailable with a user-safe message.
"""
from __future__ import annotations

import json
import time
from collections.abc import Iterator

import httpx

from app.config import DEFAULT_LLM_BASE_URL, Settings
from app.errors import LLMUnavailable
from app.generation.mock import mock_generate

RETRY_STATUS = {429, 500, 502, 503, 504}
BAD_KEY = "The API key was rejected. Check LLM_API_KEY."
MAX_RETRY_WAIT = 20.0       # never make the user wait longer than this for one retry


class _TemperatureRejected(Exception):
    """The model only accepts its default temperature; the request is repeated without the setting."""


class LLMClient:
    def __init__(self, settings: Settings, transport: httpx.BaseTransport | None = None):
        self.s = settings
        self.provider = settings.resolved_provider
        self.model = settings.llm_model or ("claude-sonnet-5-5" if self.provider == "anthropic" else "")
        self._transport = transport
        self._send_temperature = True       # switched off if the chosen model turns out to reject it

    @property
    def label(self) -> str:
        return "mock (offline demo)" if self.provider == "mock" else f"{self.provider}/{self.model or '(LLM_MODEL not set)'}"

    # ---------------------------------------------------------------- public API
    def generate(self, system: str, user: str) -> str:
        if self.provider == "mock":
            return mock_generate(system, user)
        try:
            data = self._post(*self._request(system, user, stream=False))
        except _TemperatureRejected:
            data = self._post(*self._request(system, user, stream=False))
        text = self._extract(data)
        if not text:
            raise LLMUnavailable("The model returned an empty answer.")
        return text

    def stream(self, system: str, user: str) -> Iterator[str]:
        """Yield text fragments as they arrive. Raises LLMUnavailable on failure."""
        if self.provider == "mock":
            words = mock_generate(system, user).split(" ")
            for i, w in enumerate(words):
                yield w if i == 0 else " " + w
            return
        try:
            yield from self._stream_once(system, user)
        except _TemperatureRejected:                # raised before any text was sent, so nothing repeats
            yield from self._stream_once(system, user)

    def _stream_once(self, system: str, user: str) -> Iterator[str]:
        url, headers, body = self._request(system, user, stream=True)
        try:
            with httpx.Client(timeout=self.s.llm_timeout, transport=self._transport) as http:
                with http.stream("POST", url, headers=headers, json=body) as resp:
                    if resp.status_code != 200:
                        resp.read()
                        self._raise_for_status(resp, body)
                    for line in resp.iter_lines():
                        if not line.startswith("data:"):
                            continue
                        payload = line[5:].strip()
                        if payload == "[DONE]":
                            return
                        try:
                            obj = json.loads(payload)
                        except ValueError:
                            continue
                        piece = self._stream_piece(obj)
                        if piece:
                            yield piece
        except httpx.TimeoutException:
            raise LLMUnavailable("The AI service took too long to respond.") from None
        except httpx.HTTPError as exc:
            raise LLMUnavailable(f"Could not reach the AI service ({type(exc).__name__}).") from None

    # ---------------------------------------------------------------- request building
    def _request(self, system: str, user: str, stream: bool):
        s = self.s
        if not s.llm_api_key and not (self.provider == "openai" and s.llm_is_local):
            raise LLMUnavailable("No API key configured. Set LLM_API_KEY (or LLM_PROVIDER=mock for the offline demo).")
        if not self.model:
            raise LLMUnavailable("No model configured. Set LLM_MODEL.")
        if self.provider == "anthropic":
            headers = {"x-api-key": s.llm_api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"}
            # No "temperature": current Claude models answer HTTP 400 if it is changed.
            body = {"model": self.model, "max_tokens": s.llm_max_tokens,
                    "system": system, "messages": [{"role": "user", "content": user}], "stream": stream}
            return "https://api.anthropic.com/v1/messages", headers, body
        if self.provider == "openai":
            headers = {"Content-Type": "application/json"}
            if s.llm_api_key:
                headers["Authorization"] = f"Bearer {s.llm_api_key}"
            body = {"model": self.model, "stream": stream,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
            if self._send_temperature:
                body["temperature"] = s.llm_temperature
            return (s.llm_base_url or DEFAULT_LLM_BASE_URL).rstrip("/") + "/chat/completions", headers, body
        raise LLMUnavailable(f"Unknown LLM_PROVIDER '{self.provider}'. Use openai, anthropic or mock.")

    # ---------------------------------------------------------------- response parsing
    def _extract(self, data: dict) -> str:
        try:
            if self.provider == "anthropic":
                return "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text").strip()
            return (data["choices"][0]["message"]["content"] or "").strip()
        except (KeyError, IndexError, TypeError, AttributeError):
            raise LLMUnavailable("The AI service replied in an unexpected format.") from None

    def _stream_piece(self, obj: dict) -> str:
        if self.provider == "anthropic":
            if obj.get("type") == "error":
                raise LLMUnavailable("The AI service reported an error while streaming.")
            if obj.get("type") == "content_block_delta" and obj.get("delta", {}).get("type") == "text_delta":
                return obj["delta"].get("text", "")
            return ""
        try:
            return obj["choices"][0]["delta"].get("content") or ""
        except (KeyError, IndexError, TypeError, AttributeError):
            return ""

    # ---------------------------------------------------------------- HTTP with retries
    def _post(self, url: str, headers: dict, body: dict) -> dict:
        problem = "The AI service did not respond."
        for attempt in range(self.s.llm_max_retries + 1):
            wait = self.s.llm_retry_backoff * (2 ** attempt)
            try:
                with httpx.Client(timeout=self.s.llm_timeout, transport=self._transport) as http:
                    resp = http.post(url, headers=headers, json=body)
            except httpx.TimeoutException:
                problem = "The AI service took too long to respond."
            except httpx.HTTPError as exc:
                problem = f"Could not reach the AI service ({type(exc).__name__})."
            else:
                if resp.status_code == 200:
                    try:
                        return resp.json()
                    except ValueError:
                        raise LLMUnavailable("The AI service sent an unreadable response.") from None
                if resp.status_code in RETRY_STATUS:
                    problem = "The AI service is rate-limiting requests." if resp.status_code == 429 \
                        else f"The AI service is having trouble (HTTP {resp.status_code})."
                    wait = max(wait, _retry_after(resp))
                else:
                    self._raise_for_status(resp, body)
            if attempt < self.s.llm_max_retries:
                time.sleep(wait)
        raise LLMUnavailable(f"{problem} Please try again shortly.")

    def _raise_for_status(self, resp: httpx.Response, body: dict) -> None:
        code = resp.status_code
        if code in (401, 403):
            raise LLMUnavailable(BAD_KEY)
        if code == 404:
            raise LLMUnavailable("Model or endpoint not found. Check LLM_MODEL and LLM_BASE_URL.")
        if code in RETRY_STATUS:
            raise LLMUnavailable(f"The AI service is unavailable right now (HTTP {code}).")
        try:
            data = resp.json()
            if isinstance(data, list):              # Gemini wraps its error object in a list
                data = data[0] if data else {}
            err = data.get("error", {})
            detail = (err.get("message") if isinstance(err, dict) else str(err)) or ""
        except (ValueError, AttributeError):
            detail = resp.text[:200]
        if code == 400 and "temperature" in body and "temperature" in detail.lower():
            self._send_temperature = False          # remembered, so later questions don't fail first
            raise _TemperatureRejected
        if code == 400 and "api key" in detail.lower():     # Gemini answers 400, not 401, to a bad key
            raise LLMUnavailable(BAD_KEY)
        raise LLMUnavailable(f"The AI service rejected the request (HTTP {code}). {detail[:200]}".strip())


def _retry_after(resp: httpx.Response) -> float:
    """Seconds the service asked us to wait (Retry-After header), capped; 0 if it did not say."""
    try:
        return min(max(float(resp.headers.get("retry-after", 0)), 0.0), MAX_RETRY_WAIT)
    except ValueError:
        return 0.0
