"""Offline "demo mode" so the app runs without an API key.

It is NOT an AI model - it applies simple text heuristics (first sentences, fill-in-the-blank
questions, templates) just so the whole UI flow can be tried and tested for free.
Every task prompt starts with a ``TASK: <name>`` line, which is how we pick the behaviour.
"""
from __future__ import annotations

import json
import random
import re

DEMO_NOTE = "_Demo mode: this output comes from simple rules, not an AI model. Add `LLM_API_KEY` in `.env` for real results._"


def _between(user: str) -> str:
    m = re.search(r"<<<\n(.*)\n>>>", user, flags=re.DOTALL)
    return m.group(1).strip() if m else ""


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.split()) >= 4]


def mock_generate(system: str, user: str) -> str:
    task = (re.search(r"^TASK:\s*(\w+)", user, flags=re.MULTILINE) or [None, ""])[1]
    material = _between(user)
    if task == "summarise":
        picks = _sentences(material)[:5] or [material[:200]]
        return "\n".join(f"- {s}" for s in picks) + f"\n\n{DEMO_NOTE}"
    if task == "quiz":
        return _quiz(user, material)
    if task == "improve":
        return ("## Improved answer\n" + material[:400] + "\n\n## What changed and why\n"
                "- (demo) A real model would point out missing definitions, structure and examples.\n\n"
                "## Tips for next time\n- State the definition first, then explain, then give an example.\n\n" + DEMO_NOTE)
    if task == "explain":
        topic = (re.search(r"^TOPIC:\s*(.+)$", user, flags=re.MULTILINE) or [None, "the topic"])[1]
        return (f"## Simple explanation\n(demo) A short explanation of **{topic}** would appear here.\n\n"
                "## Analogy\n(demo)\n\n## Worked example\n(demo)\n\n## Common mistakes\n- (demo)\n\n"
                "## Quick check\n1. (demo)\n\n" + DEMO_NOTE)
    return "(demo mode) No handler for this task. " + DEMO_NOTE


def _quiz(user: str, notes: str) -> str:
    wanted = int((re.search(r"exactly (\d+)", user) or [None, "3"])[1])
    vocabulary = sorted({w for w in re.findall(r"[A-Za-z]{6,}", notes)})
    questions = []
    for sentence in _sentences(notes):
        candidates = re.findall(r"[A-Za-z]{6,}", sentence)
        if not candidates:
            continue
        answer = max(candidates, key=len)
        rng = random.Random(len(sentence))
        others = list({w.lower(): w for w in vocabulary}.values())       # "Process" and "process" count once
        rng.shuffle(others)
        pool = {w.lower(): w for w in others + ["process", "system", "method", "function"]}
        pool.pop(answer.lower(), None)
        distractors = list(pool.values())[:3]
        options = distractors + [answer]
        rng.shuffle(options)
        questions.append({"question": "Fill in the blank: " + sentence.replace(answer, "_____", 1),
                          "options": options, "answer_index": options.index(answer),
                          "explanation": f"The original sentence uses '{answer}'. (demo mode)"})
        if len(questions) == wanted:
            break
    return json.dumps({"questions": questions})
