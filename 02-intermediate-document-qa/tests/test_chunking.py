import pytest

from rag.chunking import chunk_documents, split_text
from rag.ingestion import Page, ParsedDocument

LONG = " ".join(f"Sentence number {i} talks about topic {i % 7} in some detail." for i in range(200))


@pytest.mark.parametrize("size,overlap", [(200, 0), (300, 50), (800, 150), (1000, 500)])
def test_chunks_never_exceed_size(size, overlap):
    assert all(len(c) <= size for c in split_text(LONG, size, overlap))


def test_no_text_is_lost():
    chunks = split_text(LONG, 300, 50)
    joined = " ".join(chunks)
    assert all(f"Sentence number {i} " in joined for i in range(200))


def test_overlap_repeats_text_between_neighbours():
    chunks = split_text(LONG, 300, 100)
    assert len(chunks) > 3
    shared = [set(a.split()) & set(b.split()) for a, b in zip(chunks, chunks[1:])]
    assert all(len(s) > 5 for s in shared)


def test_short_and_empty_text():
    assert split_text("   ") == []
    assert split_text("Just one short line.") == ["Just one short line."]


def test_unbreakable_text_is_hard_cut():
    chunks = split_text("x" * 1000, 300, 0)
    assert [len(c) for c in chunks] == [300, 300, 300, 100]


def test_bad_parameters():
    with pytest.raises(ValueError):
        split_text("abc", 50, 0)
    with pytest.raises(ValueError):
        split_text("abc" * 100, 200, 150)


def test_chunks_keep_document_and_page():
    doc = ParsedDocument("a.pdf", [Page(1, LONG[:600]), Page(2, LONG[600:1200])])
    chunks = chunk_documents([doc], 300, 50)
    assert {c.page for c in chunks} == {1, 2}
    assert [c.chunk_id for c in chunks] == list(range(len(chunks)))
    assert chunks[0].source == "a.pdf, page 1"


def test_overlap_also_works_when_sentences_are_longer_than_the_overlap():
    text = " ".join(f"Item {i} " + "is described by one very long academic sentence " * 5 + "here." for i in range(12))
    chunks = split_text(text, 800, 150)
    assert len(chunks) > 2 and all(len(c) <= 800 for c in chunks)
    assert all(b[:80] in a for a, b in zip(chunks, chunks[1:]))
