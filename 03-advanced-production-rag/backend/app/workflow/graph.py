"""The agentic RAG workflow, expressed as a LangGraph state machine.

    START -> rewrite -> retrieve -> rerank -> filter_context --(context found)--> generate -> verify --(grounded)--> finalize -> END
                                                   |                                  ^           |
                                                   +--(nothing relevant)--> refuse ---+           +--(not grounded, retries left)--+
                                                                                   (refuse also goes to finalize)       back to generate (stricter prompt)

Each node does ONE job and returns a partial state update. Retrieval, generation and verification
live in separate modules; this file only orchestrates them. Per-node timings are recorded for observability.
"""
from __future__ import annotations

import operator
import time
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from app.config import Settings
from app.errors import AppError, LLMUnavailable
from app.generation.groundedness import check_groundedness, llm_judge
from app.generation.prompts import NOT_FOUND, qa_prompt, rewrite_prompt
from app.retrieval.rerank import ScoredChunk, hybrid_rerank
from app.schemas import (Citation, GroundednessReport, QueryRequest, QueryResponse, RetrievedChunk,
                         StepTiming)
from app.utils.text import best_snippet, citation_markers, content_tokens, jaccard, split_sentences


class RAGState(TypedDict, total=False):
    request: QueryRequest
    query: str                                   # standalone (possibly rewritten) question
    candidates: list[ScoredChunk]                # dense top-k from FAISS
    ranked: list[ScoredChunk]                    # after hybrid reranking
    context: list[ScoredChunk]                   # what the model actually sees
    answer: str
    answered: bool
    attempt: int
    groundedness: GroundednessReport | None
    needs_retry: bool
    warnings: Annotated[list[str], operator.add]
    timings: Annotated[list[StepTiming], operator.add]
    response: QueryResponse


@dataclass
class Deps:
    settings: Settings
    embedder: Any
    store: Any
    llm: Any


def is_refusal(answer: str) -> bool:
    return NOT_FOUND.lower()[:30] in answer.lower()


def build_graph(deps: Deps):
    s, embedder, store, llm = deps.settings, deps.embedder, deps.store, deps.llm
    min_relevance = s.min_relevance if s.min_relevance is not None else embedder.min_relevance

    # ------------------------------------------------------------------ nodes
    def rewrite(state: RAGState, config: RunnableConfig) -> dict:
        """Query refinement: turn a follow-up ("and its limits?") into a standalone search query."""
        req = state["request"]
        if not (req.rewrite_query and req.history):
            return {"query": req.question}
        try:
            system, user = rewrite_prompt(req.question, req.history)
            rewritten = llm.generate(system, user).strip().splitlines()[0].strip().strip('"')
            if not rewritten or len(rewritten) > s.query_rewrite_max_chars:
                raise ValueError("unusable rewrite")
            return {"query": rewritten}
        except (AppError, ValueError, IndexError):
            return {"query": req.question, "warnings": ["Query rewrite failed; the original question was used."]}

    def retrieve(state: RAGState, config: RunnableConfig) -> dict:
        req = state["request"]
        hits = store.search(embedder.embed_query(state["query"]), req.document_ids, s.retrieve_k)
        return {"candidates": [ScoredChunk(chunk, score) for chunk, score in hits]}

    def rerank(state: RAGState, config: RunnableConfig) -> dict:
        return {"ranked": hybrid_rerank(state["query"], state["candidates"], s.dense_weight)}

    def filter_context(state: RAGState, config: RunnableConfig) -> dict:
        """Context filtering: relevance gate + near-duplicate removal + size budget."""
        req = state["request"]
        kept: list[ScoredChunk] = []
        seen: list[set[str]] = []
        used_chars = 0
        for sc in state["ranked"]:
            if sc.dense < min_relevance:
                continue
            tokens = set(content_tokens(sc.chunk.text))
            if any(jaccard(tokens, other) >= 0.85 for other in seen):
                continue
            if kept and used_chars + len(sc.chunk.text) > s.context_char_budget:
                break
            kept.append(sc)
            seen.append(tokens)
            used_chars += len(sc.chunk.text)
            if len(kept) >= req.top_k:
                break
        return {"context": kept}

    def refuse(state: RAGState, config: RunnableConfig) -> dict:
        return {"answer": NOT_FOUND, "answered": False, "attempt": 0, "groundedness": None, "needs_retry": False}

    def generate(state: RAGState, config: RunnableConfig) -> dict:
        attempt = state.get("attempt", 0) + 1
        system, user = qa_prompt(state["query"], state["context"], strict=attempt > 1)
        hooks = (config or {}).get("configurable", {})
        on_token, on_reset = hooks.get("on_token"), hooks.get("on_reset")
        if attempt > 1 and on_reset:
            on_reset()                               # tell the client to discard the earlier draft

        if on_token:
            parts: list[str] = []
            try:
                for piece in llm.stream(system, user):
                    parts.append(piece)
                    on_token(piece)
                answer = "".join(parts).strip()
            except LLMUnavailable:
                if parts and on_reset:
                    on_reset()
                answer = llm.generate(system, user)  # non-streaming path has its own retries
                on_token(answer)
        else:
            answer = llm.generate(system, user)
        if not answer:
            raise LLMUnavailable("The model returned an empty answer.")
        return {"answer": answer, "answered": not is_refusal(answer), "attempt": attempt}

    def verify(state: RAGState, config: RunnableConfig) -> dict:
        if not state["answered"]:
            return {"groundedness": None, "needs_retry": False}
        report = check_groundedness(state["answer"], [sc.chunk.text for sc in state["context"]])
        warnings: list[str] = []
        if s.llm_groundedness_check:
            verdict, claims = llm_judge(llm, state["answer"], state["context"])
            if verdict is None:
                warnings.append("The LLM groundedness check was unavailable; only the lexical check was applied.")
            else:
                update: dict[str, Any] = {"method": "lexical+llm"}
                if not verdict:
                    update.update(score=min(report.score, 0.4), unsupported=report.unsupported + claims)
                report = report.model_copy(update=update)
        if report.score < s.groundedness_threshold and state["attempt"] <= s.max_regenerations:
            return {"groundedness": report, "needs_retry": True}
        if report.score < s.groundedness_threshold:
            warnings.append("Some statements may not be fully supported by the documents. Check the cited sources.")
        if report.invalid_citations:
            warnings.append(f"The answer cites non-existent source(s): {report.invalid_citations}.")
        return {"groundedness": report, "needs_retry": False, "warnings": warnings}

    def finalize(state: RAGState, config: RunnableConfig) -> dict:
        req, context = state["request"], state["context"]
        answered = state["answered"]
        used_ids = {sc.chunk.chunk_id for sc in context}
        retrieved = [RetrievedChunk(chunk_id=sc.chunk.chunk_id, doc_id=sc.chunk.doc_id, filename=sc.chunk.filename,
                                    page=sc.chunk.page, section=sc.chunk.section, text=sc.chunk.text,
                                    dense_score=round(sc.dense, 4), lexical_score=round(sc.lexical, 4),
                                    rerank_score=round(sc.rerank, 4), used_in_context=sc.chunk.chunk_id in used_ids)
                     for sc in state["ranked"][:10]]
        citations: list[Citation] = []
        if answered:
            sentences = split_sentences(state["answer"])
            for marker in dict.fromkeys(citation_markers(state["answer"])):
                if 1 <= marker <= len(context):
                    c = context[marker - 1].chunk
                    claim = " ".join(s for s in sentences if marker in citation_markers(s))
                    citations.append(Citation(marker=marker, chunk_id=c.chunk_id, filename=c.filename, page=c.page,
                                              section=c.section, snippet=best_snippet(c.text, claim)))
        report = state.get("groundedness")
        top_dense = max((sc.dense for sc in state["ranked"]), default=0.0)
        retrieval_conf = min(1.0, max(0.0, top_dense / embedder.strong_score))
        confidence = round(0.4 * retrieval_conf + 0.6 * (report.score if report else 0.0), 3) if answered else 0.0
        label = "high" if confidence >= 0.75 else "medium" if confidence >= 0.5 else "low"
        response = QueryResponse(question=req.question, rewritten_query=state["query"], answer=state["answer"],
                                 answered=answered, citations=citations, retrieved_chunks=retrieved,
                                 confidence=confidence, confidence_label=label, groundedness=report,
                                 warnings=state.get("warnings", []), attempts=state.get("attempt", 0),
                                 timings=state.get("timings", []))
        return {"response": response}

    # ------------------------------------------------------------------ wiring
    def timed(name: str, fn):
        def wrapper(state: RAGState, config: RunnableConfig) -> dict:
            started = time.perf_counter()
            update = dict(fn(state, config))
            update["timings"] = [StepTiming(step=name, ms=round((time.perf_counter() - started) * 1000, 1))]
            return update
        return wrapper

    graph = StateGraph(RAGState)
    for name, fn in [("rewrite", rewrite), ("retrieve", retrieve), ("rerank", rerank), ("filter_context", filter_context),
                     ("generate", generate), ("verify", verify), ("refuse", refuse)]:
        graph.add_node(name, timed(name, fn))
    graph.add_node("finalize", finalize)             # not timed: it reads the timings of the others

    graph.add_edge(START, "rewrite")
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("retrieve", "rerank")
    graph.add_edge("rerank", "filter_context")
    graph.add_conditional_edges("filter_context", lambda st: "generate" if st["context"] else "refuse",
                                {"generate": "generate", "refuse": "refuse"})
    graph.add_edge("generate", "verify")
    graph.add_conditional_edges("verify", lambda st: "generate" if st["needs_retry"] else "finalize",
                                {"generate": "generate", "finalize": "finalize"})
    graph.add_edge("refuse", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile()
