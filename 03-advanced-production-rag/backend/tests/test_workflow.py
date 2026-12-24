"""Behaviour of the LangGraph pipeline, driven through the service layer."""
import pytest

from app.errors import DocumentNotFound, LLMUnavailable, NoDocuments
from app.generation.prompts import NOT_FOUND
from app.schemas import ChatTurn, QueryRequest
from app.services.rag_service import InvalidRequest, RAGService
from conftest import FakeLLM

Q = "Where do the light-dependent reactions take place?"
GOOD = "The light-dependent reactions take place in the thylakoid membranes of the chloroplast [1]."
BAD = "Photosynthesis was invented by Martian colonists during the nineteenth century [1]."


def with_llm(loaded, llm) -> RAGService:
    return RAGService(loaded.settings, loaded.embedder, loaded.store, llm)


def test_grounded_answer_has_citations_scores_and_timings(loaded):
    r = loaded.query(QueryRequest(question=Q))
    assert r.answered and "thylakoid" in r.answer.lower()
    assert r.citations and r.citations[0].filename == "photosynthesis_notes.pdf" and r.citations[0].page == 2
    assert r.groundedness.score >= 0.9 and r.confidence_label in ("high", "medium") and r.attempts == 1
    assert [t.step for t in r.timings] == ["rewrite", "retrieve", "rerank", "filter_context", "generate", "verify"]
    used = [c for c in r.retrieved_chunks if c.used_in_context]
    assert used and used[0].rerank_score >= r.retrieved_chunks[-1].rerank_score


def test_off_topic_is_refused_without_calling_the_model(loaded):
    llm = FakeLLM(lambda *a: pytest.fail("model must not be called"))
    r = with_llm(loaded, llm).query(QueryRequest(question="What is the capital of France?"))
    assert not r.answered and r.answer == NOT_FOUND and r.confidence == 0 and r.citations == []
    assert llm.calls == [] and "refuse" in [t.step for t in r.timings]


def test_document_scoping_limits_retrieval(loaded):
    pdf_id, txt_id = [d.doc_id for d in loaded.list_documents()]
    wrong = loaded.query(QueryRequest(question=Q, document_ids=[txt_id]))
    assert not wrong.answered                                    # photosynthesis is not in the ML notes
    right = loaded.query(QueryRequest(question=Q, document_ids=[pdf_id]))
    assert right.answered and {c.doc_id for c in right.retrieved_chunks} == {pdf_id}


def test_followup_is_rewritten_using_history(loaded):
    def script(task, system, user, n):
        if task == "rewrite_query":
            return "Where does the Calvin cycle take place in the chloroplast?"
        return "The Calvin cycle takes place in the stroma of the chloroplast [1]."
    llm = FakeLLM(script)
    r = with_llm(loaded, llm).query(QueryRequest(
        question="And where does the second stage happen?",
        history=[ChatTurn(role="user", content="What are the stages of photosynthesis?"),
                 ChatTurn(role="assistant", content="Light-dependent reactions and the Calvin cycle.")]))
    assert r.rewritten_query.startswith("Where does the Calvin cycle") and r.answered
    assert r.rewritten_query != r.question and "stroma" in r.retrieved_chunks[0].text


def test_rewrite_failure_falls_back_to_original_question(loaded):
    def script(task, system, user, n):
        if task == "rewrite_query":
            raise LLMUnavailable("down")
        return GOOD
    r = with_llm(loaded, FakeLLM(script)).query(QueryRequest(
        question=Q, history=[ChatTurn(role="user", content="hi")]))
    assert r.rewritten_query == Q and any("rewrite" in w.lower() for w in r.warnings) and r.answered


def test_rewrite_skipped_without_history(loaded):
    llm = FakeLLM(lambda task, *a: GOOD)
    with_llm(loaded, llm).query(QueryRequest(question=Q))
    assert "rewrite_query" not in [c[0] for c in llm.calls]


def test_regeneration_loop_fixes_hallucination_with_stricter_prompt(loaded):
    replies = iter([BAD, GOOD])
    llm = FakeLLM(lambda task, system, user, n: next(replies))
    r = with_llm(loaded, llm).query(QueryRequest(question=Q))
    assert r.attempts == 2 and "thylakoid" in r.answer and r.groundedness.score >= 0.9 and not r.warnings
    first_system, second_system = llm.calls[0][1], llm.calls[1][1]
    assert "previous answer contained statements" in second_system and "previous answer" not in first_system


def test_persistent_hallucination_is_flagged_not_hidden(loaded):
    llm = FakeLLM(lambda *a: BAD)
    r = with_llm(loaded, llm).query(QueryRequest(question=Q))
    assert r.attempts == 2 and r.groundedness.score < 0.5 and r.confidence_label == "low"
    assert any("not be fully supported" in w for w in r.warnings)


def test_invalid_citation_is_reported(loaded):
    r = with_llm(loaded, FakeLLM(lambda *a: "The light-dependent reactions occur in the thylakoid membranes [9].")) \
        .query(QueryRequest(question=Q))
    assert r.groundedness.invalid_citations == [9] and r.citations == []


def test_model_refusal_is_respected(loaded):
    r = with_llm(loaded, FakeLLM(lambda *a: NOT_FOUND)).query(QueryRequest(question=Q))
    assert not r.answered and r.groundedness is None and r.citations == []


def test_llm_judge_can_veto_a_lexically_fine_answer(loaded):
    settings = loaded.settings.model_copy(update={"llm_groundedness_check": True, "max_regenerations": 0})

    def script(task, system, user, n):
        return '{"supported": false, "unsupported_claims": ["subtle claim"]}' if task == "groundedness_judge" else GOOD
    svc = RAGService(settings, loaded.embedder, loaded.store, FakeLLM(script))
    r = svc.query(QueryRequest(question=Q))
    assert r.groundedness.method == "lexical+llm" and r.groundedness.score <= 0.4 and "subtle claim" in r.groundedness.unsupported


def test_stream_events_in_order_and_tokens_rebuild_answer(loaded):
    events = list(loaded.stream(QueryRequest(question=Q)))
    names = [e["event"] for e in events]
    assert names[-1] == "final" and "context" in names and names.index("context") < names.index("token")
    streamed = "".join(e["data"]["text"] for e in events if e["event"] == "token")
    assert streamed.strip() == events[-1]["data"]["answer"].strip()
    assert [e["data"]["node"] for e in events if e["event"] == "step"][-1] == "finalize"


def test_stream_emits_reset_before_regenerated_answer(loaded):
    replies = iter([BAD, GOOD])
    events = list(with_llm(loaded, FakeLLM(lambda *a: next(replies))).stream(QueryRequest(question=Q)))
    names = [e["event"] for e in events]
    assert names.count("reset") == 1 and names.index("reset") > names.index("token")
    last_reset = len(names) - 1 - names[::-1].index("reset")
    after = "".join(e["data"]["text"] for e in events[last_reset:] if e["event"] == "token")
    assert "thylakoid" in after and events[-1]["data"]["attempts"] == 2


def test_stream_reports_llm_failure_as_error_event(loaded):
    def script(*a):
        raise LLMUnavailable("The AI service is down.")
    class Broken(FakeLLM):
        def stream(self, system, user):
            raise LLMUnavailable("The AI service is down.")
            yield
    events = list(with_llm(loaded, Broken(script)).stream(QueryRequest(question=Q)))
    assert events[-1]["event"] == "error" and "down" in events[-1]["data"]["detail"]


def test_request_level_errors(tmp_path, loaded):
    from conftest import make_settings
    empty = RAGService.from_settings(make_settings(tmp_path / "empty"))
    with pytest.raises(NoDocuments):
        empty.query(QueryRequest(question=Q))
    with pytest.raises(DocumentNotFound):
        loaded.query(QueryRequest(question=Q, document_ids=["nope"]))
    with pytest.raises(InvalidRequest):
        loaded.query(QueryRequest(question=Q, document_ids=[]))


def test_citation_snippet_shows_the_supporting_sentence_not_the_chunk_start(loaded):
    answer = "Chlorophyll a absorbs mostly red and blue wavelengths and reflects green light [1]."
    r = with_llm(loaded, FakeLLM(lambda *a: answer)).query(QueryRequest(question="What light does chlorophyll a absorb?"))
    assert r.citations[0].snippet.startswith("It absorbs mostly red and blue")
