"""Streamlit client for the RAG backend.  Talks to the FastAPI service over HTTP only (no shared code),
so the two can be deployed, scaled and replaced independently.

Run:  BACKEND_URL=http://localhost:8000 streamlit run streamlit_app.py
"""
from __future__ import annotations

import json
import os
from collections.abc import Iterator

import httpx
import streamlit as st

BACKEND = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")
TIMEOUT = httpx.Timeout(120.0, connect=5.0)
MAX_TURN_CHARS = 4000       # the backend rejects longer history turns

st.set_page_config(page_title="RAG Assistant", page_icon="🔎", layout="wide")


class ApiError(Exception):
    """A backend / network problem with a message that is safe to show."""


# --------------------------------------------------------------------------- API client
def _detail(resp: httpx.Response) -> str:
    try:
        return resp.json().get("detail") or f"HTTP {resp.status_code}"
    except ValueError:
        return f"HTTP {resp.status_code}"


def api(method: str, path: str, **kwargs):
    try:
        resp = httpx.request(method, BACKEND + path, timeout=TIMEOUT, **kwargs)
    except httpx.ConnectError:
        raise ApiError(f"Can't reach the backend at {BACKEND}. Is it running?") from None
    except httpx.HTTPError as exc:
        raise ApiError(f"Network problem talking to the backend ({type(exc).__name__}).") from None
    if resp.status_code >= 400:
        raise ApiError(_detail(resp))
    return resp.json() if resp.content else None


def stream_query(payload: dict) -> Iterator[tuple[str, dict]]:
    """Yield (event, data) pairs from the server-sent-events endpoint."""
    try:
        with httpx.stream("POST", BACKEND + "/query/stream", json=payload, timeout=TIMEOUT) as resp:
            if resp.status_code != 200:
                resp.read()
                raise ApiError(_detail(resp))
            event = None
            for line in resp.iter_lines():
                if line.startswith("event:"):
                    event = line[6:].strip()
                elif line.startswith("data:") and event:
                    yield event, json.loads(line[5:])
    except httpx.ConnectError:
        raise ApiError(f"Can't reach the backend at {BACKEND}. Is it running?") from None
    except httpx.HTTPError as exc:
        raise ApiError(f"The connection to the backend was interrupted ({type(exc).__name__}).") from None


# --------------------------------------------------------------------------- rendering
def where(item: dict) -> str:
    place = f"page {item['page']}" if item.get("page") else (item.get("section") or "")
    return f"{item['filename']}" + (f", {place}" if place else "")


def render_details(resp: dict) -> None:
    for warning in resp["warnings"]:
        st.warning(warning)
    g = resp.get("groundedness")
    bits = [f"Confidence: **{resp['confidence_label']}** ({resp['confidence']:.0%})"]
    if g:
        if g["uncited_sentences"]:
            bits.append(f"{g['uncited_sentences']} statement(s) without a citation")
        bits.append(f"groundedness {g['score']:.0%} ({g['supported_sentences']}/{g['total_sentences']} statements supported)")
    if resp["attempts"] > 1:
        bits.append(f"{resp['attempts']} generation attempts")
    st.caption(" - ".join(bits))

    if resp["citations"]:
        with st.expander(f"Citations ({len(resp['citations'])})", expanded=True):
            for c in resp["citations"]:
                st.markdown(f"**[{c['marker']}]** {where(c)}")
                st.caption(c["snippet"] + ("..." if len(c["snippet"]) >= 240 else ""))
    with st.expander(f"Retrieved chunks ({len(resp['retrieved_chunks'])}) - scores per stage"):
        st.dataframe([{"used": "yes" if c["used_in_context"] else "", "source": where(c),
                       "dense": c["dense_score"], "keyword": c["lexical_score"], "final": c["rerank_score"]}
                      for c in resp["retrieved_chunks"]], hide_index=True)
        for c in resp["retrieved_chunks"][:5]:
            st.markdown(f"**{where(c)}** - final {c['rerank_score']:.2f}")
            st.text(c["text"])
    with st.expander("Pipeline trace"):
        if resp["rewritten_query"] != resp["question"]:
            st.markdown(f"Rewritten query: _{resp['rewritten_query']}_")
        st.dataframe(resp["timings"], hide_index=True)
        if g and (g["unsupported"] or g["invalid_citations"]):
            st.markdown("**Flagged by the groundedness check**")
            for sentence in g["unsupported"]:
                st.markdown(f"- unsupported: {sentence}")
            if g["invalid_citations"]:
                st.markdown(f"- non-existent citations: {g['invalid_citations']}")


# --------------------------------------------------------------------------- sidebar
st.session_state.setdefault("messages", [])
with st.sidebar:
    st.header("Library")
    try:
        health = api("GET", "/health")
        st.caption(f"Embeddings: {health['embedder']}")
        st.caption(f"Model: {health['llm']}")
        if health["llm"].startswith("mock"):
            st.info("Offline demo model: answers are extracted sentences, not AI-written. Set LLM_API_KEY for real answers.")
        documents = api("GET", "/documents")
    except ApiError as exc:
        st.error(str(exc))
        documents, health = [], None

    uploads = st.file_uploader("Add PDF, TXT or Markdown", type=["pdf", "txt", "md"], accept_multiple_files=True)
    if st.button("Add to library", disabled=not uploads or health is None, type="primary"):
        try:
            with st.spinner("Parsing, chunking and indexing..."):
                result = api("POST", "/documents", files=[("files", (f.name, f.getvalue())) for f in uploads])
            st.session_state["upload_result"] = result      # shown after the rerun, which clears the page
            st.rerun()
        except ApiError as exc:
            st.error(str(exc))
    if result := st.session_state.pop("upload_result", None):
        for doc in result["documents"]:
            st.success(f"{doc['filename']}: {doc['n_chunks']} chunks")
        for skipped in result["skipped"]:
            st.error(f"{skipped['filename']}: {skipped['reason']}")

    selected: list[str] = []
    if documents:
        st.subheader("Search in")
        for doc in documents:
            c1, c2 = st.columns([5, 1])
            if c1.checkbox(doc["filename"], value=True, key=f"scope_{doc['doc_id']}",
                           help=f"{doc['n_chunks']} chunks" + (f", {doc['n_pages']} pages" if doc["n_pages"] else "")):
                selected.append(doc["doc_id"])
            if c2.button("x", key=f"del_{doc['doc_id']}", help="Remove this document"):
                try:
                    api("DELETE", f"/documents/{doc['doc_id']}")
                    st.rerun()
                except ApiError as exc:
                    st.error(str(exc))
    st.divider()
    top_k = st.slider("Chunks given to the model", 1, 10, 5)
    rewrite = st.toggle("Rewrite follow-up questions", value=True)
    streaming = st.toggle("Stream the answer", value=True)
    if st.button("Clear chat"):
        st.session_state["messages"] = []
        st.rerun()

# --------------------------------------------------------------------------- chat
st.title("Document Q&A")
st.caption("Answers come only from your documents, with citations and a visible retrieval trace.")

for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("details"):
            render_details(message["details"])

if not documents:
    st.info("Add at least one document in the sidebar to start asking questions.")

question = st.chat_input("Ask about your documents...", disabled=not documents)
if question:
    st.session_state["messages"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not selected:
            st.warning("Select at least one document under 'Search in'.")
        else:
            history = [{"role": m["role"], "content": m["content"][:MAX_TURN_CHARS]} for m in st.session_state["messages"][:-1]][-6:]
            payload = {"question": question, "top_k": top_k, "history": history, "rewrite_query": rewrite,
                       "document_ids": None if len(selected) == len(documents) else selected}
            status = None
            try:
                if streaming:
                    status = st.status("Searching your documents...", expanded=False)
                    placeholder, text, final = st.empty(), "", None
                    for event, data in stream_query(payload):
                        if event == "step":
                            status.update(label=f"Step: {data['node'].replace('_', ' ')}")
                        elif event == "context":
                            status.update(label=f"Found {len(data['chunks'])} relevant passage(s); writing the answer...")
                        elif event == "token":
                            text += data["text"]
                            placeholder.markdown(text + " ▌")
                        elif event == "reset":
                            text = ""
                            status.update(label="Checking the draft against the sources; rewriting...")
                        elif event == "final":
                            final = data
                        elif event == "error":
                            raise ApiError(data["detail"])
                    status.update(label="Done", state="complete")
                    if final is None:
                        raise ApiError("The answer stream ended unexpectedly. Please try again.")
                else:
                    with st.spinner("Searching your documents..."):
                        final = api("POST", "/query", json=payload)
                (placeholder if streaming else st).markdown(final["answer"])
                render_details(final)
                st.session_state["messages"].append({"role": "assistant", "content": final["answer"], "details": final})
            except ApiError as exc:
                if status:
                    status.update(label="Stopped", state="error")
                st.error(str(exc))
