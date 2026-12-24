"""Retrieval + grounded-answer tests on the real sample documents (offline hashing embedder)."""
import json
from pathlib import Path

import pytest

from llm_client import LLMClient, LLMConfig
from rag.about_files import FileInfo, answer_about_files
from rag.chunking import chunk_documents
from rag.embeddings import HashingEmbedder
from rag.ingestion import parse_file
from rag.qa import NOT_FOUND, InvalidQuestion, answer_question, build_prompt, cited_numbers, validate_question
from rag.vector_store import VectorStore

ROOT = Path(__file__).resolve().parent.parent
EVAL = json.loads((ROOT / "experiments" / "eval_questions.json").read_text())


@pytest.fixture(scope="module")
def store():
    docs = [parse_file(p.name, p.read_bytes()) for p in sorted((ROOT / "sample_docs").iterdir())]
    s = VectorStore(HashingEmbedder())
    s.build(chunk_documents(docs, 800, 150))
    return s


@pytest.fixture
def demo():
    return LLMClient(LLMConfig(provider="mock"))


def test_retrieval_finds_the_right_chunk_for_every_eval_question(store):
    misses = []
    for item in EVAL:
        hits = store.search(item["question"], k=3)
        if not any(e.lower() in h.chunk.text.lower() for h in hits for e in item["expect"]):
            misses.append(item["question"])
    assert not misses


def test_answer_is_grounded_and_cited(store, demo):
    ans = answer_question("Where do the light-dependent reactions take place?", store, demo)
    assert ans.grounded and ans.model_called
    assert "thylakoid" in ans.text.lower() and "[1]" in ans.text
    assert "photosynthesis_notes.pdf, page" in ans.used[0].chunk.source
    assert "QUESTION:" in ans.prompt
    assert 1 in cited_numbers(ans.text, len(ans.used))
    assert cited_numbers("A [2][4]. B [1, 3]. C [9]. D [0]. E [note].", 4) == {1, 2, 3, 4}   # 9 and 0 are not sources
    assert cited_numbers("No citation here.", 4) == set()


def test_off_topic_question_is_refused_without_calling_the_model(store):
    class Boom:
        def generate(self, *a):
            raise AssertionError("model must not be called when nothing relevant is retrieved")

    ans = answer_question("What is the capital of France?", store, Boom())
    assert ans.text == NOT_FOUND and not ans.grounded and not ans.model_called and ans.used == []
    assert ans.hits  # evidence is still returned so the UI can show what was (not) found

    # questions about the files themselves are answered from the app's own counts, also without the model
    files = [FileInfo("ml_basics.txt", None, 5), FileInfo("photosynthesis_notes.pdf", 3, 4)]
    assert answer_about_files("How many chunks are there?", files).startswith("**9 chunks**")
    assert answer_about_files("how many pages does photosynthesis_notes.pdf have", files).startswith("**3 pages**")
    assert "`ml_basics.txt`" in answer_about_files("What files did I upload?", files)
    for about_content in ("How many documents were used in the study?", "What is this document about?",
                          "How many chunks did the experiment use?", "Which documents are needed for a visa?"):
        assert answer_about_files(about_content, files) is None


def test_model_refusal_is_detected():
    class Refuser:
        def generate(self, system, user):
            return NOT_FOUND

    s = VectorStore(HashingEmbedder())
    s.build(chunk_documents([parse_file("a.txt", b"Mitochondria produce ATP for the cell. " * 5)], 300, 0))
    ans = answer_question("What do mitochondria produce?", s, Refuser())
    assert ans.model_called and not ans.grounded and ans.used == []


@pytest.mark.parametrize("bad", ["", "   ", None, "?!?", "x" * 1001])
def test_invalid_questions(bad):
    with pytest.raises(InvalidQuestion):
        validate_question(bad)


def test_prompt_numbers_sources_in_order(store):
    hits = store.search("overfitting", k=2)
    prompt = build_prompt("What is overfitting?", hits)
    assert prompt.index("[1] ") < prompt.index("[2] ") < prompt.index("QUESTION:")


def test_refusal_with_curly_apostrophe_is_detected(store):
    class Curly:
        def generate(self, system, user):
            return NOT_FOUND.replace("'", "\u2019")

    ans = answer_question("What is overfitting?", store, Curly())
    assert ans.model_called and not ans.grounded
