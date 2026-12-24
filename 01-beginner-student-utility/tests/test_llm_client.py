"""API integration tests using a fake HTTP layer (no network, no key)."""
import json

import httpx
import pytest

from llm_client import LLMClient, LLMConfig, LLMError


def client(handler, **cfg):
    config = LLMConfig(provider=cfg.pop("provider", "openai"), api_key=cfg.pop("api_key", "k"),
                       model="m", retry_backoff=0, **cfg)
    return LLMClient(config, transport=httpx.MockTransport(handler))


def test_openai_request_and_parse():
    seen = {}

    def handler(request):
        seen["url"], seen["auth"], seen["body"] = str(request.url), request.headers["authorization"], json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": " hello "}}]})

    assert client(handler).generate("sys", "usr") == "hello"
    assert seen["url"].endswith("/chat/completions") and seen["auth"] == "Bearer k"
    assert seen["body"]["messages"][0] == {"role": "system", "content": "sys"}


def test_anthropic_request_and_parse():
    seen = {}

    def handler(request):
        seen["headers"], seen["body"] = request.headers, json.loads(request.content)
        return httpx.Response(200, json={"content": [{"type": "text", "text": "hi "}, {"type": "text", "text": "there"}]})

    assert client(handler, provider="anthropic").generate("sys", "usr") == "hi there"
    assert seen["headers"]["x-api-key"] == "k" and "anthropic-version" in seen["headers"]
    assert seen["body"]["system"] == "sys" and seen["body"]["messages"][0]["content"] == "usr"


def test_bad_key_gives_friendly_error():
    with pytest.raises(LLMError, match="API key was rejected"):
        client(lambda r: httpx.Response(401, json={})).generate("s", "u")


def test_rate_limit_retries_then_succeeds():
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) < 3:
            return httpx.Response(429, json={})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    assert client(handler).generate("s", "u") == "ok" and len(calls) == 3


def test_persistent_server_error_fails_after_retries():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(503, json={})

    with pytest.raises(LLMError, match="try again"):
        client(handler).generate("s", "u")
    assert len(calls) == 3  # 1 try + 2 retries


def test_timeout_and_connection_errors():
    def timeout(request):
        raise httpx.ReadTimeout("slow")

    def refused(request):
        raise httpx.ConnectError("no network")

    with pytest.raises(LLMError, match="too long"):
        client(timeout).generate("s", "u")
    with pytest.raises(LLMError, match="Could not reach"):
        client(refused).generate("s", "u")


def test_bad_request_shows_provider_message():
    handler = lambda r: httpx.Response(400, json={"error": {"message": "model not allowed"}})
    with pytest.raises(LLMError, match="model not allowed"):
        client(handler).generate("s", "u")


@pytest.mark.parametrize("payload", [{}, {"choices": []}, {"choices": [{"message": {"content": ""}}]}])
def test_malformed_or_empty_payloads(payload):
    with pytest.raises(LLMError):
        client(lambda r: httpx.Response(200, json=payload)).generate("s", "u")


def test_not_json_body():
    with pytest.raises(LLMError, match="could not be read"):
        client(lambda r: httpx.Response(200, text="<html>")).generate("s", "u")


def test_missing_key_and_model_and_provider():
    with pytest.raises(LLMError, match="No API key"):
        LLMClient(LLMConfig(provider="openai", api_key="", model="m")).generate("s", "u")
    with pytest.raises(LLMError, match="No model"):
        LLMClient(LLMConfig(provider="openai", api_key="k", model="")).generate("s", "u")
    with pytest.raises(LLMError, match="Unknown LLM_PROVIDER"):
        LLMClient(LLMConfig(provider="banana", api_key="k", model="m")).generate("s", "u")


def test_env_autodetect(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    assert LLMConfig.from_env().provider == "mock"
    monkeypatch.setenv("LLM_API_KEY", "abc")
    assert LLMConfig.from_env().provider == "openai"


# ------------------------------------------------------------- behaviour of current real-world APIs
def test_anthropic_never_sends_temperature():
    """Current Claude models reject a changed temperature with HTTP 400."""
    def handler(request):
        if "temperature" in json.loads(request.content):
            return httpx.Response(400, json={"error": {"message": "temperature is not supported"}})
        return httpx.Response(200, json={"content": [{"type": "text", "text": "ok"}]})

    assert client(handler, provider="anthropic").generate("s", "u") == "ok"


def test_openai_model_that_rejects_temperature_is_retried_without_it():
    sent = []

    def handler(request):
        body = json.loads(request.content)
        sent.append("temperature" in body)
        if "temperature" in body:
            return httpx.Response(400, json={"error": {"message": "Unsupported value: 'temperature'"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    c = client(handler)
    assert c.generate("s", "u") == "ok" and c.generate("s", "u") == "ok"
    assert sent == [True, False, False]      # remembered: the second question does not fail first


def test_retry_after_header_is_respected_and_capped(monkeypatch):
    waits = []
    monkeypatch.setattr("llm_client.time.sleep", waits.append)
    replies = iter([httpx.Response(429, headers={"retry-after": "7"}, json={}),
                    httpx.Response(429, headers={"retry-after": "9999"}, json={}),
                    httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})])
    assert client(lambda r: next(replies)).generate("s", "u") == "ok"
    assert waits == [7, 20]


def test_untouched_env_example_starts_demo_mode(monkeypatch):
    """README promise: copy .env.example to .env, change nothing, and the app still works."""
    from pathlib import Path

    from dotenv import dotenv_values
    for key, value in dotenv_values(Path(__file__).resolve().parent.parent / ".env.example").items():
        monkeypatch.setenv(key, value or "")
    assert LLMClient().is_mock


def test_env_autodetects_anthropic_keys_and_local_servers(monkeypatch):
    for name in ("LLM_PROVIDER", "LLM_API_KEY", "LLM_MODEL", "LLM_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LLM_API_KEY", "sk-ant-test")
    assert LLMConfig.from_env().provider == "anthropic" and LLMConfig.from_env().model
    monkeypatch.setenv("LLM_API_KEY", "")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1")
    assert LLMConfig.from_env().provider == "openai"


def test_local_server_works_without_a_key():
    def handler(request):
        assert "authorization" not in request.headers
        return httpx.Response(200, json={"choices": [{"message": {"content": "local"}}]})

    assert client(handler, api_key="", base_url="http://localhost:11434/v1").generate("s", "u") == "local"


def test_gemini_style_errors_are_readable():
    """Gemini wraps errors in a list and answers 400 (not 401) when the key is wrong."""
    def reply(message):
        return lambda r: httpx.Response(400, json=[{"error": {"code": 400, "message": message}}])

    with pytest.raises(LLMError, match="API key was rejected"):
        client(reply("API key not valid. Please pass a valid API key.")).generate("s", "u")
    with pytest.raises(LLMError, match="rejected the request: Input is too long$"):
        client(reply("Input is too long")).generate("s", "u")
