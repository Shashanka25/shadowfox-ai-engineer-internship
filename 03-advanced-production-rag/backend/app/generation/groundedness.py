"""Groundedness verification - "is the answer actually supported by the retrieved sources?"

Layer 1 (always on, free, deterministic): sentence-level lexical support check.
    For each sentence of the answer, what fraction of its content words appear in the source(s) it cites
    (or in any source if it cites none)? >= 50% -> supported. Score = share of supported words.
    Every figure must also appear there: "a 90% split" is not supported by a source that says 70%.
    Also flags citations that point to non-existent sources and sentences that cite nothing.
Layer 2 (optional, LLM_GROUNDEDNESS_CHECK=true): an LLM "judge" prompt returns supported / unsupported claims.

This is a heuristic safety net, not a proof: it catches invented facts and wrong citations well, but
cannot judge subtle logical errors. The pipeline uses it to trigger one stricter regeneration.
"""
from __future__ import annotations

import json
import re

from app.errors import AppError
from app.generation.prompts import judge_prompt
from app.schemas import GroundednessReport
from app.utils.text import citation_markers, content_tokens, missing_figures, split_sentences, strip_citations

SUPPORT_RATIO = 0.5
MIN_TOKENS = 3          # shorter sentences ("Yes.") are not checkable


def check_groundedness(answer: str, sources: list[str]) -> GroundednessReport:
    source_tokens = [set(content_tokens(s)) for s in sources]
    invalid = sorted({m for m in citation_markers(answer) if not 1 <= m <= len(sources)})

    total_w = supported_w = checked = supported_n = uncited = 0
    unsupported: list[str] = []
    sentences = split_sentences(answer)
    for i, sentence in enumerate(sentences):
        markers = citation_markers(sentence)
        claim = strip_citations(sentence).strip()
        if not markers and claim.rstrip("*_ ").endswith(":") and i + 1 < len(sentences):
            continue                                # "The two stages are:" only introduces the list, which is checked below
        tokens = set(content_tokens(claim))
        if len(tokens) < MIN_TOKENS:
            continue
        if not markers:
            uncited += 1
        valid = [m for m in markers if 1 <= m <= len(sources)]
        if valid:                                   # may combine facts from all the sources it cites
            pool = [set().union(*(source_tokens[m - 1] for m in valid))]
            evidence = " ".join(sources[m - 1] for m in valid)
        else:
            pool, evidence = source_tokens, " ".join(sources)
        support = max((len(tokens & p) / len(tokens) for p in pool), default=0.0)
        if missing_figures(claim, evidence):
            support = 0.0
        checked += 1
        total_w += len(tokens)
        if support >= SUPPORT_RATIO:
            supported_n += 1
            supported_w += len(tokens)
        else:
            unsupported.append(claim)

    score = supported_w / total_w if total_w else (0.5 if invalid else 1.0)
    if invalid:
        score *= 0.7
    return GroundednessReport(score=round(score, 3), total_sentences=checked, supported_sentences=supported_n,
                              unsupported=unsupported, invalid_citations=invalid, uncited_sentences=uncited)


def llm_judge(llm, answer: str, context) -> tuple[bool | None, list[str]]:
    """Returns (verdict, unsupported_claims); verdict is None when the judge failed or was unparsable."""
    try:
        system, user = judge_prompt(answer, context)
        raw = llm.generate(system, user)
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        data = json.loads(match.group(0)) if match else {}
        if isinstance(data.get("supported"), bool):
            return data["supported"], [str(c) for c in data.get("unsupported_claims", [])][:5]
    except (AppError, ValueError, AttributeError):
        pass
    return None, []
