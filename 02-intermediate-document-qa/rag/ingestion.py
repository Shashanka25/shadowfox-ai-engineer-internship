"""Step 1 - Document ingestion: validate the upload and extract clean text.

PDFs are read page by page so every chunk can later be cited with its page number.
All problems (wrong type, empty, encrypted, corrupted, scanned/no text) raise IngestionError
with a message the UI shows directly.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_TYPES = (".pdf", ".txt", ".md")
MAX_FILE_BYTES = 15 * 1024 * 1024


class IngestionError(ValueError):
    """A file could not be turned into text. The message is safe to show to the user."""


@dataclass
class Page:
    number: int | None      # None for plain-text files
    text: str


@dataclass
class ParsedDocument:
    name: str
    pages: list[Page]               # only pages that contain text
    n_pages: int | None = None      # every page of a PDF, blank ones too; None for plain-text files

    @property
    def n_chars(self) -> int:
        return sum(len(p.text) for p in self.pages)


def parse_file(name: str, data: bytes) -> ParsedDocument:
    ext = Path(name).suffix.lower()
    if ext not in SUPPORTED_TYPES:
        raise IngestionError(f"'{name}': unsupported file type '{ext or 'none'}'. "
                             f"Upload {', '.join(t.upper().lstrip('.') for t in SUPPORTED_TYPES)} files.")
    if not data:
        raise IngestionError(f"'{name}' is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise IngestionError(f"'{name}' is {len(data) / 1e6:.1f} MB; the limit is {MAX_FILE_BYTES // 1_000_000} MB.")

    pages, n_pages = _parse_pdf(name, data) if ext == ".pdf" else (_parse_text(name, data), None)
    if not any(p.text.strip() for p in pages):
        hint = " It may be a scanned PDF - run OCR on it first." if ext == ".pdf" else ""
        raise IngestionError(f"'{name}' contains no readable text.{hint}")
    return ParsedDocument(name=name, pages=pages, n_pages=n_pages)


def _parse_text(name: str, data: bytes) -> list[Page]:
    if b"\x00" in data[:4096]:
        raise IngestionError(f"'{name}' looks like a binary file, not text.")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252", errors="replace")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    return [Page(None, re.sub(r"\n{3,}", "\n\n", text).strip())]


def _parse_pdf(name: str, data: bytes) -> tuple[list[Page], int]:
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise IngestionError(f"'{name}' is password-protected. Remove the password and upload again.")
        pages = []
        for number, page in enumerate(reader.pages, start=1):
            text = _clean_pdf_text(page.extract_text() or "")
            if text:
                pages.append(Page(number, text))
        return pages, len(reader.pages)
    except IngestionError:
        raise
    except Exception as exc:  # pypdf raises many different error types for broken files
        raise IngestionError(f"'{name}' could not be read as a PDF ({type(exc).__name__}). "
                             "The file may be corrupted.") from None


def _clean_pdf_text(text: str) -> str:
    text = text.replace("\x00", "").replace("\r\n", "\n")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)        # re-join words hyphenated across lines
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)         # PDF line wraps are not paragraph breaks
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()
