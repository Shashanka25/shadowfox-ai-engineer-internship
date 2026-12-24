import json

from conftest import PDF, TXT

Q = "Where do the light-dependent reactions take place?"


def upload(client, *paths, extra=()):
    files = [("files", (p.name, p.read_bytes())) for p in paths] + list(extra)
    return client.post("/documents", files=files)


def parse_sse(text: str) -> list[tuple[str, dict]]:
    out = []
    for block in filter(None, text.split("\n\n")):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["embedder"].startswith("hashing") and body["llm"].startswith("mock")


def test_upload_list_duplicate_delete(client):
    r = upload(client, PDF, TXT, extra=[("files", ("notes.docx", b"nope"))])
    assert r.status_code == 200
    body = r.json()
    assert len(body["documents"]) == 2 and body["skipped"][0]["filename"] == "notes.docx"
    assert body["documents"][0]["n_pages"] == 3

    again = upload(client, PDF).json()
    assert again["documents"][0]["doc_id"] == body["documents"][0]["doc_id"]
    assert len(client.get("/documents").json()) == 2

    doc_id = body["documents"][0]["doc_id"]
    assert client.delete(f"/documents/{doc_id}").status_code == 204
    gone = client.delete(f"/documents/{doc_id}")
    assert gone.status_code == 404 and gone.json()["error"] == "document_not_found"


def test_upload_with_only_bad_files_reports_reasons(client):
    r = upload(client, extra=[("files", ("a.exe", b"x")), ("files", ("empty.txt", b""))])
    assert r.status_code == 200 and r.json()["documents"] == [] and len(r.json()["skipped"]) == 2


def test_upload_without_files_is_rejected(client):
    r = client.post("/documents")
    assert r.status_code == 422 and r.json()["error"] == "invalid_request"


def test_oversized_upload_is_skipped(client, service):
    service.settings.max_upload_mb = 1
    r = client.post("/documents", files=[("files", ("big.txt", b"a" * 1_100_000))]).json()
    assert r["documents"] == [] and "larger" in r["skipped"][0]["reason"]


def test_query_returns_typed_response(client):
    upload(client, PDF, TXT)
    r = client.post("/query", json={"question": Q})
    assert r.status_code == 200
    body = r.json()
    assert body["answered"] and body["citations"] and 0 <= body["confidence"] <= 1
    assert {"retrieved_chunks", "groundedness", "timings", "rewritten_query"} <= body.keys()


def test_query_validation_errors_use_uniform_shape(client):
    upload(client, PDF)
    for payload in ({"question": ""}, {"question": "???"}, {"question": "ok", "top_k": 99}, {}):
        r = client.post("/query", json=payload)
        assert r.status_code == 422 and set(r.json()) == {"error", "detail"}


def test_query_without_documents_is_409(client):
    r = client.post("/query", json={"question": Q})
    assert r.status_code == 409 and r.json()["error"] == "no_documents"


def test_query_unknown_document_is_404(client):
    upload(client, PDF)
    r = client.post("/query", json={"question": Q, "document_ids": ["ghost"]})
    assert r.status_code == 404


def test_stream_endpoint_sends_sse_events(client):
    upload(client, PDF)
    with client.stream("POST", "/query/stream", json={"question": Q}) as r:
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        text = "".join(r.iter_text())
    events = parse_sse(text)
    names = [n for n, _ in events]
    assert names[-1] == "final" and names.count("token") > 3
    assert events[-1][1]["answered"] is True


def test_stream_validation_errors_are_normal_http_errors(client):
    r = client.post("/query/stream", json={"question": Q})        # nothing uploaded
    assert r.status_code == 409 and r.json()["error"] == "no_documents"
