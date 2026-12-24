"""Step 2 - Chunking: cut long text into overlapping, sentence-friendly pieces.

Why chunk at all?  An embedding represents ONE topic well, and the model prompt has a limited
size. Whole documents are too big and too mixed; single sentences lose context.

How it works (a "recursive" splitter):
  1. Try to split on the biggest natural boundary first: blank line (paragraph) -> new line ->
     sentence end -> comma -> space.  Pieces that are still too long are split with the next separator.
  2. Greedily pack the small pieces into chunks of at most ``chunk_size`` characters.
  3. Start each new chunk with the last ~``overlap`` characters of the previous one so an idea
     that straddles a boundary is still fully contained in at least one chunk.
Chunks never cross a PDF page boundary, so each chunk has exactly one page number to cite.
"""
from __future__ import annotations

from dataclasses import dataclass

from rag.ingestion import ParsedDocument

SEPARATORS = ("\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ")


@dataclass(frozen=True)
class Chunk:
    chunk_id: int
    doc_name: str
    page: int | None
    text: str

    @property
    def source(self) -> str:
        return f"{self.doc_name}, page {self.page}" if self.page else self.doc_name


def _split_recursive(text: str, size: int, seps: tuple[str, ...]) -> list[str]:
    if len(text) <= size:
        return [text]
    if not seps:                                   # no separator left: hard cut
        return [text[i:i + size] for i in range(0, len(text), size)]
    sep, rest = seps[0], seps[1:]
    if sep not in text:
        return _split_recursive(text, size, rest)
    parts = text.split(sep)
    pieces = [p + sep for p in parts[:-1]] + [parts[-1]]      # keep the separator with its piece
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


def split_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    if chunk_size < 100:
        raise ValueError("chunk_size must be at least 100 characters")
    if not 0 <= overlap <= chunk_size // 2:
        raise ValueError("overlap must be between 0 and half of chunk_size")
    text = text.strip()
    if not text:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for piece in _split_recursive(text, chunk_size, SEPARATORS):
        if current and current_len + len(piece) > chunk_size:
            chunks.append("".join(current).strip())
            keep: list[str] = []                    # carry the tail of this chunk into the next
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


def chunk_documents(docs: list[ParsedDocument], chunk_size: int = 800, overlap: int = 150) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        for page in doc.pages:
            for text in split_text(page.text, chunk_size, overlap):
                chunks.append(Chunk(len(chunks), doc.name, page.number, text))
    return chunks
