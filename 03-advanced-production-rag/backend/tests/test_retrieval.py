import json

import numpy as np
import pytest

from app.errors import DocumentNotFound
from app.ingestion.chunking import Chunk
from app.ingestion.pipeline import ingest
from app.retrieval.embeddings import HashingEmbedder
from app.retrieval.rerank import ScoredChunk, bm25, hybrid_rerank
from app.retrieval.vector_store import VectorStore
from conftest import PDF, TXT


def add(store, path):
    d = ingest(path.name, path.read_bytes(), 900, 150, 10**7)
    return store.add(d.doc_id, path.name, d.chunks, d.parsed.n_pages, d.parsed.n_chars)


@pytest.fixture
def store(tmp_path):
    s = VectorStore(tmp_path, HashingEmbedder())
    add(s, PDF)
    add(s, TXT)
    return s


def top(store, question, doc_ids=None, k=3):
    return store.search(store.embedder.embed_query(question), doc_ids, k)


def test_search_finds_relevant_chunk_across_documents(store):
    assert "thylakoid" in top(store, "Where do the light-dependent reactions occur?")[0][0].text
    assert "harmonic mean" in top(store, "How is the F1 score defined?")[0][0].text


def test_document_scoped_search(store):
    pdf_id, txt_id = [d.doc_id for d in store.list()]
    only_txt = top(store, "light-dependent reactions thylakoid", doc_ids=[txt_id], k=5)
    assert only_txt and all(c.doc_id == txt_id for c, _ in only_txt)
    assert all(c.doc_id == pdf_id for c, _ in top(store, "overfitting", doc_ids=[pdf_id], k=5))


def test_add_same_document_twice_is_idempotent(store):
    before = len(store.list())
    add(store, PDF)
    assert len(store.list()) == before


def test_persistence_roundtrip(tmp_path, store):
    reloaded = VectorStore(tmp_path, HashingEmbedder())
    assert [d.filename for d in reloaded.list()] == [d.filename for d in store.list()]
    assert "stroma" in top(reloaded, "Where does the Calvin cycle happen?")[0][0].text


def test_embedder_change_triggers_reembedding(tmp_path, store):
    other = VectorStore(tmp_path, HashingEmbedder(n_features=1024))     # different id/dim
    assert all(d.embedder == "hashing:1024" for d in other.list())
    assert "stroma" in top(other, "Where does the Calvin cycle happen?")[0][0].text
    meta = json.loads(next((tmp_path / "docs").glob("*/meta.json")).read_text())
    assert meta["embedder"] == "hashing:1024"


def test_delete_and_unknown_ids(store):
    doc_id = store.list()[0].doc_id
    store.delete(doc_id)
    assert doc_id not in [d.doc_id for d in store.list()]
    assert not (store.root / doc_id).exists()
    with pytest.raises(DocumentNotFound):
        store.delete(doc_id)
    with pytest.raises(DocumentNotFound):
        store.require(["nope"])


def test_corrupted_folder_does_not_break_startup(tmp_path, store):
    (tmp_path / "docs" / "broken").mkdir()
    (tmp_path / "docs" / "broken" / "meta.json").write_text("{not json")
    assert len(VectorStore(tmp_path, HashingEmbedder()).list()) == 2


def test_bm25_prefers_exact_rare_term():
    docs = [["alpha", "beta", "common"], ["common", "common", "common"], ["zeta", "common"]]
    scores = bm25(["zeta"], docs)
    assert scores[2] > scores[0] == scores[1] == 0


def test_hybrid_rerank_promotes_exact_match_over_slightly_higher_dense():
    mk = lambda i, text: Chunk(f"c{i}", "d", "f.txt", text)
    vague = ScoredChunk(mk(1, "General discussion about learning systems and data."), dense=0.50)
    exact = ScoredChunk(mk(2, "The RuBisCO enzyme fixes carbon dioxide."), dense=0.45)
    ranked = hybrid_rerank("What does RuBisCO do?", [vague, exact], dense_weight=0.5)
    assert ranked[0] is exact and ranked[0].lexical == 1.0
    assert hybrid_rerank("anything", [], 0.5) == []


def test_keyword_score_sees_the_heading_path():
    mk = lambda i, section: ScoredChunk(Chunk(f"c{i}", "d", "f.md", "Ports are listed below.", section=section), dense=0.4)
    network, docker = mk(1, "Network"), mk(2, "Setup > Docker")
    assert hybrid_rerank("docker ports", [network, docker], 0.6)[0] is docker
