"""Chunking strategy: recursive splitting (paragraph > line > sentence > clause > word) packed to
``chunk_size`` characters with ``overlap`` carried into the next chunk.

Defaults (900 chars ~ 200 tokens, 150 overlap ~ 17%) keep one idea per chunk and let several chunks
fit comfortably in the prompt; see the intermediate project's chunk-size experiment for the method.
Chunks never cross a page / heading boundary, so each has exactly one page or section to cite.
"""
from __future__ import annotations

from dataclasses import dataclass

from app.ingestion.parsers import ParsedDocument

SEPARATORS = ("\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    filename: str
    text: str
    page: int | None = None
    section: str | None = None

    @property
    def embed_text(self) -> str:
        """Heading path is embedded together with the text so 'Docker > Ports' context isn't lost."""
        return f"{self.section}\n{self.text}" if self.section else self.text

    def to_json(self) -> dict:
        return {"chunk_id": self.chunk_id, "doc_id": self.doc_id, "filename": self.filename,
                "text": self.text, "page": self.page, "section": self.section}


def _split_recursive(text: str, size: int, seps: tuple[str, ...]) -> list[str]:
    if len(text) <= size:
        return [text]
    if not seps:
        return [text[i:i + size] for i in range(0, len(text), size)]
    sep, rest = seps[0], seps[1:]
    if sep not in text:
        return _split_recursive(text, size, rest)
    parts = text.split(sep)
    pieces = [p + sep for p in parts[:-1]] + [parts[-1]]
    out: list[str] = []
    for piece in pieces:
        if piece:
            out.extend([piece] if len(piece) <= size else _split_recursive(piece, size, rest))
    return out


def _word_tail(text: str, size: int) -> str:
    """The last ``size`` characters of ``text``, starting at a whole word."""
    if len(text) <= size:
        return text
    tail = text[len(text) - size:]
    if not text[len(text) - size - 1].isspace() and " " in tail.strip():
        tail = tail[tail.index(" ") + 1:]           # drop the word that was cut in half
    return tail


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if not 0 <= overlap <= chunk_size // 2:
        raise ValueError("overlap must be between 0 and half of chunk_size")
    text = text.strip()
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for piece in _split_recursive(text, chunk_size, SEPARATORS) if text else []:
        if current and current_len + len(piece) > chunk_size:
            chunks.append("".join(current).strip())
            keep: list[str] = []
            kept = 0
            for old in reversed(current):
                if kept + len(old) > overlap:
                    break
                keep.insert(0, old)
                kept += len(old)
            while keep and kept + len(piece) > chunk_size:
                kept -= len(keep.pop(0))
            room = min(overlap, chunk_size - len(piece))
            if kept < room // 2:                    # last sentence is longer than the overlap: take its end
                tail = _word_tail("".join(current), room)
                keep, kept = [tail], len(tail)
            current, current_len = keep, kept
        current.append(piece)
        current_len += len(piece)
    if "".join(current).strip():
        chunks.append("".join(current).strip())
    return [c for c in chunks if c]


def chunk_document(doc: ParsedDocument, doc_id: str, chunk_size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for section in doc.sections:
        for text in split_text(section.text, chunk_size, overlap):
            chunks.append(Chunk(f"{doc_id}:{len(chunks)}", doc_id, doc.filename, text, section.page, section.heading))
    return chunks
