"""Multi-format parsing: PDF, TXT and Markdown -> a list of Sections (text + page / heading).

Keeping the page number (PDF) or heading path (Markdown) with the text is what makes precise
citations possible later.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path

from app.errors import IngestionError

SUPPORTED = {".pdf", ".txt", ".md", ".markdown"}


@dataclass
class Section:
    text: str
    page: int | None = None
    heading: str | None = None


@dataclass
class ParsedDocument:
    filename: str
    sections: list[Section] = field(default_factory=list)

    @property
    def n_pages(self) -> int | None:
        pages = [s.page for s in self.sections if s.page]
        return max(pages) if pages else None

    @property
    def n_chars(self) -> int:
        return sum(len(s.text) for s in self.sections)


def parse_document(filename: str, data: bytes) -> ParsedDocument:
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED:
        raise IngestionError(f"'{filename}': unsupported type '{ext or 'none'}'. Supported: PDF, TXT, Markdown.")
    if not data:
        raise IngestionError(f"'{filename}' is empty.")
    if ext == ".pdf":
        sections = _parse_pdf(filename, data)
    else:
        text = _decode(filename, data)
        sections = _parse_markdown(text) if ext in (".md", ".markdown") else [Section(_normalise(text))]
    sections = [s for s in sections if s.text.strip()]
    if not sections:
        hint = " It may be a scanned PDF; run OCR first." if ext == ".pdf" else ""
        raise IngestionError(f"'{filename}' contains no readable text.{hint}")
    return ParsedDocument(filename, sections)


def _decode(filename: str, data: bytes) -> str:
    if b"\x00" in data[:4096]:
        raise IngestionError(f"'{filename}' looks like a binary file, not text.")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def _normalise(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _parse_pdf(filename: str, data: bytes) -> list[Section]:
    from pypdf import PdfReader

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise IngestionError(f"'{filename}' is password-protected.")
        out = []
        for number, page in enumerate(reader.pages, start=1):
            raw = (page.extract_text() or "").replace("\x00", "")
            raw = re.sub(r"(\w)-\n(\w)", r"\1\2", raw)         # re-join hyphenated line breaks
            raw = re.sub(r"(?<!\n)\n(?!\n)", " ", raw)          # PDF line wraps are not paragraphs
            out.append(Section(_normalise(raw), page=number))
        return out
    except IngestionError:
        raise
    except Exception as exc:
        raise IngestionError(f"'{filename}' could not be read as a PDF ({type(exc).__name__}); it may be corrupted.") from None


def _parse_markdown(text: str) -> list[Section]:
    """Split on headings; each section remembers its heading path, e.g. 'Setup > Docker'."""
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    buf: list[str] = []
    in_fence = False

    def flush() -> None:
        body = "\n".join(buf).strip()
        if body:
            sections.append(Section(body, heading=" > ".join(h for _, h in stack) or None))
        buf.clear()

    for line in text.replace("\r\n", "\n").split("\n"):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        match = None if in_fence else re.match(r"^(#{1,6})\s+(.*?)\s*#*\s*$", line)
        if match:
            flush()
            level = len(match.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, match.group(2)))
        else:
            buf.append(line)
    flush()
    return sections
