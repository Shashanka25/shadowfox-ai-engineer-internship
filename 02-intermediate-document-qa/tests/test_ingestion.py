import io
from pathlib import Path

import pytest
from pypdf import PdfWriter

from rag.ingestion import MAX_FILE_BYTES, IngestionError, parse_file

SAMPLES = Path(__file__).resolve().parent.parent / "sample_docs"


def test_txt_utf8_with_bom_and_markdown():
    doc = parse_file("n.txt", "\ufeffHello world.\r\n\r\nSecond paragraph.".encode("utf-8"))
    assert doc.pages[0].number is None and doc.pages[0].text.startswith("Hello world.")
    assert "# Title" in parse_file("n.md", b"# Title\n\nBody text here.").pages[0].text


def test_latin1_fallback():
    assert "caf" in parse_file("n.txt", "caf\xe9 au lait".encode("cp1252")).pages[0].text


def test_real_pdf_gives_page_numbers():
    doc = parse_file("p.pdf", (SAMPLES / "photosynthesis_notes.pdf").read_bytes())
    assert [p.number for p in doc.pages] == list(range(1, len(doc.pages) + 1))
    assert "thylakoid" in " ".join(p.text for p in doc.pages)


@pytest.mark.parametrize("name,data,match", [
    ("x.docx", b"abc", "unsupported"),
    ("noext", b"abc", "unsupported"),
    ("e.txt", b"", "empty"),
    ("b.txt", b"abc\x00\x01\x02", "binary"),
    ("w.txt", b"   \n  \n", "no readable text"),
    ("big.txt", b"a" * (MAX_FILE_BYTES + 1), "limit"),
    ("bad.pdf", b"this is not a pdf", "could not be read"),
])
def test_invalid_files_give_clear_errors(name, data, match):
    with pytest.raises(IngestionError, match=match):
        parse_file(name, data)


def test_scanned_pdf_without_text_layer():
    buf = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.write(buf)
    with pytest.raises(IngestionError, match="scanned|OCR"):
        parse_file("scan.pdf", buf.getvalue())


def test_encrypted_pdf():
    buf = io.BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.encrypt("secret")
    writer.write(buf)
    with pytest.raises(IngestionError, match="password|could not be read"):
        parse_file("locked.pdf", buf.getvalue())
