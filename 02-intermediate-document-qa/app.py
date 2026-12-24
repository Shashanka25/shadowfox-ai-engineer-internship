"""DocQA - Intermediate level: ask questions about your own PDF / text documents (Streamlit).

Pipeline: upload -> extract text -> chunk -> embed -> vector search -> grounded answer (+ sources).
Run:  streamlit run app.py
"""
from __future__ import annotations

import html
import re
import time

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from llm_client import LLMClient, LLMError  # noqa: E402
from rag.about_files import FileInfo, answer_about_files  # noqa: E402
from rag.chunking import chunk_documents  # noqa: E402
from rag.embeddings import get_embedder  # noqa: E402
from rag.ingestion import SUPPORTED_TYPES, IngestionError, parse_file  # noqa: E402
from rag.qa import Answer, InvalidQuestion, answer_question, cited_numbers  # noqa: E402
from rag.vector_store import VectorStore  # noqa: E402

st.set_page_config(page_title="DocQA", page_icon="🔎", layout="wide")

STOPWORDS = set("the a an of to in on for and or is are was were what which who how why when where does do did with "
                "by as at from that this it its into about can".split())


@st.cache_resource(show_spinner="Loading the embedding model (first run downloads it)...")
def load_embedder():
    return get_embedder()


@st.cache_resource
def load_llm() -> LLMClient:
    return LLMClient()


def highlight(text: str, question: str) -> str:
    """HTML-escape the chunk, then <mark> the question's keywords so the evidence is easy to spot."""
    safe = html.escape(text)
    words = {w for w in re.findall(r"[A-Za-z0-9]{4,}", question.lower()) if w not in STOPWORDS}
    if words:
        pattern = re.compile(r"\b(" + "|".join(map(re.escape, sorted(words, key=len, reverse=True))) + r")\b", re.I)
        safe = pattern.sub(r"<mark>\1</mark>", safe)
    return f"<div style='white-space:pre-wrap;line-height:1.5'>{safe}</div>"


def process_documents(files, chunk_size: int, overlap: int) -> None:
    """Steps 1-4: extract, chunk, embed, index. Problems with single files are reported, not fatal."""
    docs, problems = [], []
    for f in files:
        try:
            docs.append(parse_file(f.name, f.getvalue()))
        except IngestionError as exc:
            problems.append(str(exc))
    st.session_state["problems"] = problems
    if not docs:
        st.session_state.pop("store", None)
        return
    chunks = chunk_documents(docs, chunk_size, overlap)
    store = VectorStore(load_embedder())
    started = time.perf_counter()
    store.build(chunks)
    st.session_state["store"] = store
    st.session_state["stats"] = {
        "docs": len(docs), "chunks": len(chunks), "avg": sum(len(c.text) for c in chunks) // len(chunks),
        "seconds": time.perf_counter() - started, "chunk_size": chunk_size, "overlap": overlap,
        "files": [FileInfo(d.name, d.n_pages, len(chunk_documents([d], chunk_size, overlap))) for d in docs]}
    st.session_state.pop("answer", None)


# ------------------------------------------------------------------ sidebar
llm = load_llm()
embedder = load_embedder()
with st.sidebar:
    st.header("Settings")
    chunk_size = st.slider("Chunk size (characters)", 300, 2000, 800, 50,
                           help="Smaller = more precise matches; larger = more context per chunk.")
    overlap = st.slider("Chunk overlap (characters)", 0, 400, 150, 10)
    top_k = st.slider("Chunks to retrieve", 1, 8, 4)
    st.divider()
    st.caption(f"Embeddings: {embedder.name}")
    st.caption(f"Answer model: {llm.label}")
    if llm.is_mock:
        st.warning("Demo mode: answers are the best-matching sentence, not AI-written. "
                   "Add LLM_API_KEY to .env for real answers.")
    if embedder.name.startswith("hashing"):
        st.info("Using the offline word-matching fallback. Install sentence-transformers for semantic search.")

st.title("DocQA")
st.caption("Upload your notes, ask a question, and get an answer taken from your documents - with the evidence shown.")

# ------------------------------------------------------------------ step 1: upload
st.subheader("1. Upload documents")
files = st.file_uploader("PDF, TXT or MD files", type=[t.lstrip(".") for t in SUPPORTED_TYPES],
                         accept_multiple_files=True)
if st.button("Process documents", type="primary", disabled=not files):
    if overlap > chunk_size // 2:
        st.warning("Overlap can be at most half of the chunk size.")
    else:
        with st.spinner("Reading, chunking and indexing..."):
            process_documents(files, chunk_size, overlap)

for problem in st.session_state.get("problems", []):
    st.error(problem)

stats = st.session_state.get("stats")
store: VectorStore | None = st.session_state.get("store")
if store and stats:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Documents", stats["docs"])
    c2.metric("Chunks", stats["chunks"])
    c3.metric("Avg characters", stats["avg"])
    c4.metric("Indexed in", f"{stats['seconds']:.1f}s")
    if (stats["chunk_size"], stats["overlap"]) != (chunk_size, overlap):
        st.info("Chunk settings changed since the last run - click **Process documents** to apply them.")

# ------------------------------------------------------------------ step 2: ask
st.subheader("2. Ask a question")
if not store:
    st.info("Upload at least one document and click **Process documents** to start.")
else:
    with st.form("ask"):
        question = st.text_input("Your question", placeholder="e.g. Where does the Calvin cycle take place?")
        asked = st.form_submit_button("Get answer", type="primary")
    if asked:
        st.session_state.pop("answer", None)
        try:
            with st.spinner("Searching your documents..."):
                started = time.perf_counter()
                about_files = answer_about_files(question, stats.get("files", []))
                if about_files:          # e.g. "How many chunks are there?": the app knows, the documents don't
                    result = Answer(about_files, [], [], True, "", model_called=False)
                else:
                    result = answer_question(question, store, llm, top_k=top_k)
            st.session_state["answer"] = (question.strip(), result, time.perf_counter() - started)
        except InvalidQuestion as exc:
            st.warning(str(exc))
        except LLMError as exc:
            st.error(f"{exc}\n\nThe retrieved passages are fine - press **Get answer** to retry.")

    saved = st.session_state.get("answer")
    if saved:
        q, result, seconds = saved
        st.divider()
        if result.grounded:
            st.markdown(result.text)
        else:
            st.warning(result.text)
            st.caption("Try rephrasing, or check that the right document is uploaded.")
        if not result.hits:
            st.caption("Answered from the app's own file details - no search or model call needed")
        else:
            st.caption(f"{len(result.used)} source(s) used - {seconds:.1f}s - "
                       f"{'model called' if result.model_called else 'no model call: nothing relevant enough was found'}")

            st.markdown("#### Evidence: retrieved chunks")
            open_numbers = cited_numbers(result.text, len(result.used)) or {1}   # no citation: open the best match
            for hit in result.hits:
                used_number = next((i for i, u in enumerate(result.used, 1) if u.chunk.chunk_id == hit.chunk.chunk_id), None)
                label = f"[{used_number}] " if used_number else "(not used) "
                with st.expander(f"{label}{hit.chunk.source}  -  similarity {hit.score:.2f}", expanded=used_number in open_numbers):
                    st.progress(max(0.0, min(1.0, hit.score)))
                    st.markdown(highlight(hit.chunk.text, q), unsafe_allow_html=True)
            if result.prompt:
                with st.expander("Prompt sent to the model"):
                    st.code(result.prompt, language=None, wrap_lines=True)
