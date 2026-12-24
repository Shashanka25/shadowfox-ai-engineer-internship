"""Offline stand-in for an LLM (extractive, rule-based) so the whole pipeline - including streaming,
citations and groundedness checks - runs and is testable without an API key. Not an AI model."""
from __future__ import annotations

import re

from app.generation.prompts import NOT_FOUND
from app.utils.text import content_tokens

_SOURCE = re.compile(r"^\[(\d+)\] source=[^\n]*\n(.*?)(?=\n\n\[\d+\] source=|\n\nQUESTION:|\n\nANSWER:)",
                     flags=re.DOTALL | re.MULTILINE)


def mock_generate(system: str, user: str) -> str:
    task = (re.search(r"^TASK:\s*(\w+)", user, flags=re.MULTILINE) or [None, ""])[1]
    if task == "rewrite_query":
        return user.split("FOLLOW-UP QUESTION:", 1)[1].strip()
    if task == "groundedness_judge":
        return '{"supported": true, "unsupported_claims": []}'
    if task == "grounded_qa":
        question = user.rsplit("QUESTION:", 1)[1]
        q = set(content_tokens(question))
        scored = []
        for number, body in _SOURCE.findall(user):
            for sentence in re.split(r"(?<=[.!?])\s+", body.strip()):
                overlap = len(q & set(content_tokens(sentence)))
                if overlap:
                    scored.append((overlap, number, sentence.strip()))
        if not scored:
            return NOT_FOUND
        best = sorted(scored, key=lambda s: -s[0])[:2]
        return " ".join(f"{sentence} [{number}]" for _, number, sentence in best)
    return NOT_FOUND
