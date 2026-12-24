import io

import pytest
from pypdf import PdfWriter

from app.errors import IngestionError
from app.ingestion.chunking import chunk_document, split_text
from app.ingestion.parsers import Section, parse_document
from app.ingestion.pipeline import ingest
from conftest import PDF, TXT

MD = b"# Guide\nIntro text.\n## Setup\nInstall it.\n```\n# not a heading\n```\n## Usage\nRun it.\n"


def test_markdown_sections_keep_heading_path_and_ignore_code_fences():
    sections = parse_document("g.md", MD).sections
    assert [s.heading for s in sections] == ["Guide", "Guide > Setup", "Guide > Usage"]
    assert "# not a heading" in sections[1].text


def test_pdf_pages_are_preserved():
    doc = parse_document("p.pdf", PDF.read_bytes())
    assert doc.n_pages == 3 and [s.page for s in doc.sections] == [1, 2, 3]


def test_txt_single_section():
    assert len(parse_document("a.txt", TXT.read_bytes()).sections) == 1


@pytest.mark.parametrize("name,data,match", [
    ("x.docx", b"abc", "unsupported"),
    ("e.txt", b"", "empty"),
    ("b.txt", b"ab\x00cd", "binary"),
    ("w.md", b"  \n ", "no readable text"),
    ("bad.pdf", b"not a pdf", "could not be read"),
])
def test_bad_files(name, data, match):
    with pytest.raises(IngestionError, match=match):
        parse_document(name, data)


def test_scanned_pdf_has_no_text():
    buf = io.BytesIO()
    w = PdfWriter()
    w.add_blank_page(width=100, height=100)
    w.write(buf)
    with pytest.raises(IngestionError, match="scanned|OCR"):
        parse_document("scan.pdf", buf.getvalue())


def test_size_limit_enforced_in_pipeline():
    with pytest.raises(IngestionError, match="limit"):
        ingest("big.txt", b"a" * 2_000_000, 900, 150, 1_000_000)


def test_doc_id_is_content_hash():
    a = ingest("one.txt", TXT.read_bytes(), 900, 150, 10**7)
    b = ingest("renamed.txt", TXT.read_bytes(), 900, 150, 10**7)
    assert a.doc_id == b.doc_id
    assert all(c.chunk_id.startswith(a.doc_id) for c in a.chunks)


@pytest.mark.parametrize("size,overlap", [(200, 0), (500, 100), (900, 150)])
def test_chunks_respect_size_and_cover_text(size, overlap):
    text = " ".join(f"Fact number {i} is about subject {i % 5}." for i in range(300))
    chunks = split_text(text, size, overlap)
    assert all(len(c) <= size for c in chunks)
    assert all(f"Fact number {i} " in " ".join(chunks) for i in range(300))


def test_chunks_carry_page_section_and_embed_text():
    doc = parse_document("g.md", MD)
    chunks = chunk_document(doc, "d1", 900, 150)
    assert chunks[1].section == "Guide > Setup" and chunks[1].embed_text.startswith("Guide > Setup\n")
    assert chunk_document(parse_document("p.pdf", PDF.read_bytes()), "d2", 900, 150)[0].page == 1


def test_bad_overlap():
    with pytest.raises(ValueError):
        split_text("x " * 500, 200, 150)


def test_overlap_also_works_when_sentences_are_longer_than_the_overlap():
    from app.ingestion.chunking import split_text
    text = " ".join(f"Item {i} " + "is described by one very long academic sentence " * 5 + "here." for i in range(12))
    chunks = split_text(text, 900, 150)
    assert len(chunks) > 2 and all(len(c) <= 900 for c in chunks)
    assert all(b[:80] in a for a, b in zip(chunks, chunks[1:]))
