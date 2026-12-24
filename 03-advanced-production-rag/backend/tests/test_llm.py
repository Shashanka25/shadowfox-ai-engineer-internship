"""LLM client against a fake HTTP layer: request shape, parsing, retries, streaming, errors."""
import json

import httpx
import pytest

from app.config import Settings
from app.errors import LLMUnavailable
from app.generation.llm import LLMClient


def make(handler, provider="openai", **kw):
    s = Settings(llm_provider=provider, llm_api_key=kw.pop("key", "k"), llm_model="m", llm_retry_backoff=0,
                 _env_file=None, **kw)
    return LLMClient(s, transport=httpx.MockTransport(handler))


def sse(*payloads) -> httpx.Response:
    body = "".join(f"data: {p if isinstance(p, str) else json.dumps(p)}\n\n" for p in payloads)
    return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})


def test_openai_generate_and_request_shape():
    seen = {}

    def handler(req):
        seen.update(url=str(req.url), body=json.loads(req.content), auth=req.headers["authorization"])
        return httpx.Response(200, json={"choices": [{"message": {"content": " hi "}}]})

    assert make(handler).generate("sys", "usr") == "hi"
    assert seen["url"].endswith("/chat/completions") and seen["auth"] == "Bearer k" and seen["body"]["stream"] is False


def test_anthropic_generate_and_headers():
    seen = {}

    def handler(req):
        seen.update(headers=req.headers, body=json.loads(req.content), url=str(req.url))
        return httpx.Response(200, json={"content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]})

    assert make(handler, "anthropic").generate("sys", "usr") == "ab"
    assert seen["url"] == "https://api.anthropic.com/v1/messages" and seen["headers"]["x-api-key"] == "k"
    assert seen["body"]["system"] == "sys"


def test_openai_stream_pieces():
    handler = lambda req: sse({"choices": [{"delta": {"role": "assistant"}}]}, {"choices": [{"delta": {"content": "Hel"}}]},
                              {"choices": [{"delta": {"content": "lo"}}]}, "[DONE]")
    assert "".join(make(handler).stream("s", "u")) == "Hello"


def test_anthropic_stream_pieces_and_error_event():
    ok = lambda req: sse({"type": "message_start"}, {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hi"}},
                         {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "!"}}, {"type": "message_stop"})
    assert "".join(make(ok, "anthropic").stream("s", "u")) == "Hi!"
    err = lambda req: sse({"type": "error", "error": {"message": "overloaded"}})
    with pytest.raises(LLMUnavailable):
        list(make(err, "anthropic").stream("s", "u"))


def test_stream_http_errors_become_llm_unavailable():
    with pytest.raises(LLMUnavailable, match="API key"):
        list(make(lambda r: httpx.Response(401, json={})).stream("s", "u"))
    with pytest.raises(LLMUnavailable, match="unavailable"):
        list(make(lambda r: httpx.Response(503, json={})).stream("s", "u"))


def test_retries_then_success_and_exhaustion():
    calls = []

    def flaky(req):
        calls.append(1)
        return httpx.Response(429, json={}) if len(calls) < 3 else httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})
    assert make(flaky).generate("s", "u") == "ok" and len(calls) == 3

    calls.clear()

    def down(req):
        calls.append(1)
        return httpx.Response(500, json={})
    with pytest.raises(LLMUnavailable, match="try again"):
        make(down).generate("s", "u")
    assert len(calls) == 3


@pytest.mark.parametrize("response,match", [
    (httpx.Response(401, json={}), "API key"),
    (httpx.Response(404, json={}), "not found"),
    (httpx.Response(400, json={"error": {"message": "bad model"}}), "bad model"),
    (httpx.Response(400, json=[{"error": {"message": "Please pass a valid API key"}}]), "API key was rejected"),  # Gemini
    (httpx.Response(400, json=[{"error": {"message": "too long"}}]), r"\(HTTP 400\)\. too long$"),
    (httpx.Response(200, json={"choices": []}), "unexpected format"),
    (httpx.Response(200, json={"choices": [{"message": {"content": ""}}]}), "empty"),
    (httpx.Response(200, text="<html>"), "unreadable"),
])
def test_error_mapping(response, match):
    with pytest.raises(LLMUnavailable, match=match):
        make(lambda r: response).generate("s", "u")


def test_network_failures():
    def timeout(r):
        raise httpx.ReadTimeout("slow")

    def refused(r):
        raise httpx.ConnectError("x")
    with pytest.raises(LLMUnavailable, match="too long"):
        make(timeout).generate("s", "u")
    with pytest.raises(LLMUnavailable, match="Could not reach"):
        make(refused).generate("s", "u")
    with pytest.raises(LLMUnavailable, match="too long"):
        list(make(timeout).stream("s", "u"))


def test_configuration_errors_and_mock_streaming():
    with pytest.raises(LLMUnavailable, match="API key"):
        LLMClient(Settings(llm_provider="openai", llm_model="m", _env_file=None)).generate("s", "u")
    with pytest.raises(LLMUnavailable, match="model"):
        LLMClient(Settings(llm_provider="openai", llm_api_key="k", _env_file=None)).generate("s", "u")
    with pytest.raises(LLMUnavailable, match="Unknown"):
        LLMClient(Settings(llm_provider="x", llm_api_key="k", llm_model="m", _env_file=None)).generate("s", "u")
    assert Settings(llm_api_key="k", _env_file=None).resolved_provider == "openai"
    assert Settings(_env_file=None).resolved_provider == "mock"


# ------------------------------------------------------------- behaviour of current real-world APIs
def test_anthropic_never_sends_temperature():
    """Current Claude models reject a changed temperature with HTTP 400."""
    bodies = []

    def handler(req):
        bodies.append(json.loads(req.content))
        if bodies[-1]["stream"]:
            return sse({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "ok"}})
        return httpx.Response(200, json={"content": [{"type": "text", "text": "ok"}]})

    c = make(handler, "anthropic")
    assert c.generate("s", "u") == "ok" and "".join(c.stream("s", "u")) == "ok"
    assert all("temperature" not in b for b in bodies)


@pytest.mark.parametrize("streaming", [False, True])
def test_openai_model_that_rejects_temperature_is_retried_without_it(streaming):
    sent = []

    def handler(req):
        body = json.loads(req.content)
        sent.append("temperature" in body)
        if "temperature" in body:
            return httpx.Response(400, json={"error": {"message": "Unsupported value: 'temperature'"}})
        if body["stream"]:
            return sse({"choices": [{"delta": {"content": "ok"}}]}, "[DONE]")
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    c = make(handler)
    ask = (lambda: "".join(c.stream("s", "u"))) if streaming else (lambda: c.generate("s", "u"))
    assert ask() == "ok" and ask() == "ok"
    assert sent == [True, False, False]      # remembered: the second question does not fail first


def test_retry_after_header_is_respected_and_capped(monkeypatch):
    waits = []
    monkeypatch.setattr("app.generation.llm.time.sleep", waits.append)
    replies = iter([httpx.Response(429, headers={"retry-after": "7"}, json={}),
                    httpx.Response(429, headers={"retry-after": "9999"}, json={}),
                    httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})])
    assert make(lambda r: next(replies)).generate("s", "u") == "ok"
    assert waits == [7, 20]


def test_untouched_env_example_starts_demo_mode():
    """README promise: copy .env.example to .env, change nothing, and the app still works."""
    from pathlib import Path
    example = Path(__file__).resolve().parents[2] / ".env.example"
    assert Settings(_env_file=example).resolved_provider == "mock"


def test_provider_autodetection_for_anthropic_keys_and_local_servers():
    assert Settings(llm_api_key="sk-ant-x", _env_file=None).resolved_provider == "anthropic"
    local = dict(llm_base_url="http://localhost:11434/v1", _env_file=None)
    assert Settings(**local).resolved_provider == "openai"

    def handler(req):
        assert "authorization" not in req.headers
        return httpx.Response(200, json={"choices": [{"message": {"content": "local"}}]})
    c = LLMClient(Settings(llm_model="m", **local), transport=httpx.MockTransport(handler))
    assert c.generate("s", "u") == "local"


def test_blank_values_in_a_copied_env_example_do_not_hide_the_shared_env(tmp_path):
    shared, project = tmp_path / "shared.env", tmp_path / "project.env"
    shared.write_text("LLM_API_KEY=k\nLLM_MODEL=m\n")
    project.write_text("LLM_API_KEY=\nLLM_MODEL=other\n")
    s = Settings(_env_file=(shared, project))
    assert s.llm_api_key == "k" and s.llm_model == "other"
