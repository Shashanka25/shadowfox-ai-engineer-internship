"""Small text helpers shared by retrieval and verification."""
from __future__ import annotations

import re

STOPWORDS = frozenset("""a an the of to in on for and or but is are was were be been being what which who whom whose how why
when where does do did with by as at from that this these those it its into about can could should would will
there their they them he she his her you your we our i me my not no yes if then than so such also may might""".split())

_CITATION = re.compile(r"\[(\d+)\]")
_CITATION_AFTER_STOP = re.compile(r"([.!?])((?:[ \t]*\[\d+\])+)")


def stem(word: str) -> str:
    """Very light stemmer: enough for 'reactions' ~ 'reaction', 'absorbs' ~ 'absorb'."""
    if len(word) > 5:
        for suffix in ("ing", "ed", "es", "s"):
            if word.endswith(suffix):
                return word[: -len(suffix)]
    elif len(word) > 3 and word.endswith("s"):
        return word[:-1]
    return word


def content_tokens(text: str) -> list[str]:
    return [stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS and len(w) > 1]


def strip_citations(text: str) -> str:
    return _CITATION.sub("", text)


def citation_markers(text: str) -> list[int]:
    return [int(m) for m in _CITATION.findall(text)]


_NUMBER_WORDS = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten".split())}


def missing_figures(claim: str, evidence: str) -> set[str]:
    """Stand-alone figures in ``claim`` that ``evidence`` never mentions, e.g. {'90'} for 90% vs 70%.

    Digits inside names (CO2, C4, F1) are ignored, '1,200' equals '1200', and 'two' in the evidence covers '2'.
    """
    def plain(text: str) -> str:
        return re.sub(r"(?<=\d),(?=\d{3})", "", text)

    claimed = set(re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?!\w)", plain(claim)))
    known = set(re.findall(r"\d+(?:\.\d+)?", plain(evidence)))
    known |= {_NUMBER_WORDS[w] for w in re.findall(r"[a-z]+", evidence.lower()) if w in _NUMBER_WORDS}
    return claimed - known


def split_sentences(text: str) -> list[str]:
    """Sentences with their citations. 'Fact one. [1] Fact two. [2]' keeps [1] with fact one."""
    text = _CITATION_AFTER_STOP.sub(r"\2\1", text)
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p and p.strip()]


def best_snippet(text: str, claim: str, size: int = 240) -> str:
    """The part of ``text`` that backs ``claim``: up to ``size`` characters from its best-matching sentence on."""
    wanted = set(content_tokens(strip_citations(claim)))
    starts = [0] + [m.end() for m in re.finditer(r"(?<=[.!?])\s+|\n+", text) if m.end() < len(text)]
    ends = starts[1:] + [len(text)]
    best = max(range(len(starts)), key=lambda i: len(wanted & set(content_tokens(text[starts[i]:ends[i]]))))
    return text[starts[best]:starts[best] + size].strip()


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if (a or b) else 0.0
