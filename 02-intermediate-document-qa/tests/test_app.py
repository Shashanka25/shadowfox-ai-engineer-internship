import os
from pathlib import Path

os.environ["LLM_PROVIDER"] = "mock"
os.environ["EMBEDDING_BACKEND"] = "hashing"

from streamlit.testing.v1 import AppTest  # noqa: E402

from rag.about_files import FileInfo  # noqa: E402
from rag.chunking import chunk_documents  # noqa: E402
from rag.embeddings import HashingEmbedder  # noqa: E402
from rag.ingestion import parse_file  # noqa: E402
from rag.qa import Answer  # noqa: E402
from rag.vector_store import VectorStore  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")


def indexed_session() -> AppTest:
    docs = [parse_file(p.name, p.read_bytes()) for p in sorted((ROOT / "sample_docs").iterdir())]
    store = VectorStore(HashingEmbedder())
    store.build(chunk_documents(docs, 800, 150))
    at = AppTest.from_file(APP, default_timeout=30)
    at.session_state["store"] = store
    at.session_state["stats"] = {"docs": 2, "chunks": len(store.chunks), "avg": 500, "seconds": 0.1,
                                 "chunk_size": 800, "overlap": 150,
                                 "files": [FileInfo(d.name, d.n_pages, len(chunk_documents([d], 800, 150))) for d in docs]}
    return at.run()


def test_loads_and_asks_for_upload_first():
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception
    assert any("Upload at least one document" in i.value for i in at.info)


def test_empty_question_warns():
    at = indexed_session()
    at.button[1].click().run()      # button[0] = Process documents, button[1] = Get answer
    assert not at.exception and any("Type a question" in w.value for w in at.warning)


def test_question_shows_answer_and_evidence():
    at = indexed_session()
    at.text_input[0].set_value("Where does the Calvin cycle take place?")
    at.button[1].click().run()
    assert not at.exception
    assert any("stroma" in m.value.lower() for m in at.markdown)
    assert len(at.expander) >= 2

    # the passages that the answer cites are the ones that are open; without a citation it is the best match
    hits = at.session_state["store"].search("What happens if the learning rate is too high?", k=4)
    for text, opened in (("It may diverge [2][4].", [2, 4]), ("It may diverge [3].", [3]), ("It may diverge.", [1])):
        at.session_state["answer"] = ("learning rate", Answer(text, hits, hits, True, "", True), 0.1)
        at.run()
        assert not at.exception
        assert [i for i, e in enumerate(at.expander[:4], start=1) if e.proto.expanded] == opened


def test_off_topic_question_shows_not_found():
    at = indexed_session()
    at.text_input[0].set_value("Who won the football world cup?")
    at.button[1].click().run()
    assert not at.exception and any("couldn't find" in w.value for w in at.warning)

    at.text_input[0].set_value("How many chunks are there?")     # the app knows this one itself: no evidence to show
    at.button[1].click().run()
    assert not at.exception and not at.expander and not any("couldn't find" in w.value for w in at.warning)
    assert any(m.value.startswith(f"**{len(at.session_state['store'].chunks)} chunks**") for m in at.markdown)
