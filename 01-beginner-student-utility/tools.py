"""The four study tools. Each one: validate input -> build prompt -> call model -> check output.

The UI (app.py) only calls these functions and handles ValidationError / LLMError, so all the
logic can be tested without Streamlit.
"""
from __future__ import annotations

import prompts
from llm_client import LLMClient, LLMError
from validators import (ValidationError, parse_quiz, validate_choice, validate_int,
                        validate_text)

__all__ = ["summarise", "generate_quiz", "improve_answer", "explain_concept",
           "ValidationError", "LLMError"]


def summarise(client: LLMClient, text: str, style: str, length: str) -> str:
    notes = validate_text(text, "Your notes", min_chars=80)
    validate_choice(style, list(prompts.STYLES), "summary style")
    validate_choice(length, list(prompts.LENGTHS), "summary length")
    p = prompts.summarise(notes, style, length)
    return client.generate(p.system, p.user)


def generate_quiz(client: LLMClient, text: str, n_questions: int, difficulty: str) -> list[dict]:
    notes = validate_text(text, "Your notes", min_chars=80)
    n = validate_int(n_questions, 1, 10, "Number of questions")
    validate_choice(difficulty, prompts.DIFFICULTIES, "difficulty")
    p = prompts.quiz(notes, n, difficulty)

    raw = client.generate(p.system, p.user)
    try:
        return parse_quiz(raw)[:n]
    except ValueError as exc:  # includes json.JSONDecodeError
        # One automatic retry: tell the model exactly what was wrong.
        retry = (p.user + f"\n\nYour previous reply could not be used: {exc}. "
                          "Reply with ONLY the JSON object in the required shape.")
        raw = client.generate(p.system, retry)
        try:
            return parse_quiz(raw)[:n]
        except ValueError:
            raise LLMError("The model didn't return a usable quiz this time. Please try again.") from None


def improve_answer(client: LLMClient, question: str, answer: str) -> str:
    q = validate_text(question, "The question", min_chars=8, max_chars=1000, min_words=2)
    a = validate_text(answer, "Your answer", min_chars=20)
    p = prompts.improve_answer(q, a)
    return client.generate(p.system, p.user)


def explain_concept(client: LLMClient, topic: str, level: str, context: str = "") -> str:
    t = validate_text(topic, "The topic", min_chars=3, max_chars=300, min_words=1)
    validate_choice(level, list(prompts.LEVELS), "level")
    extra = context.strip()[:1000]
    p = prompts.explain_concept(t, level, extra)
    return client.generate(p.system, p.user)
