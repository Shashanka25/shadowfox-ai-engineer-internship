"""Input validation (before the API call) and output validation (after it)."""
from __future__ import annotations

import json
import re
import unicodedata


class ValidationError(ValueError):
    """Raised when user input cannot be sent to the model. Message is shown to the user."""


MIN_CHARS = 20
MAX_CHARS = 12_000


def validate_text(text: str | None, field: str = "Input", min_chars: int = MIN_CHARS,
                  max_chars: int = MAX_CHARS, min_words: int = 3) -> str:
    """Return cleaned text or raise ValidationError with a helpful message."""
    cleaned = re.sub(r"[ \t]+", " ", (text or "").strip())
    if not cleaned:
        raise ValidationError(f"{field} is empty. Paste or type something first.")
    if len(cleaned) < min_chars:
        raise ValidationError(f"{field} is too short ({len(cleaned)} characters). "
                              f"Add a little more - at least {min_chars} characters.")
    if len(cleaned) > max_chars:
        raise ValidationError(f"{field} is too long ({len(cleaned):,} characters). "
                              f"The limit is {max_chars:,}; try one section at a time.")
    # Reject keyboard-mash / symbol-only input. Letters, combining marks and digits in
    # any script count as "readable", so Hindi / Telugu / etc. notes pass.
    visible = [ch for ch in cleaned if not ch.isspace()]
    readable = sum(unicodedata.category(ch)[0] in "LMN" for ch in visible)
    words = re.findall(r"\w{2,}", cleaned)
    if readable / len(visible) < 0.5 or len(words) < min_words:
        raise ValidationError(f"{field} doesn't look like readable text. Please enter real sentences.")
    return cleaned


def validate_choice(value: str, allowed: list[str], field: str) -> str:
    if value not in allowed:
        raise ValidationError(f"Invalid {field}: '{value}'. Choose one of: {', '.join(allowed)}.")
    return value


def validate_int(value: int, low: int, high: int, field: str) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        raise ValidationError(f"{field} must be a whole number.") from None
    if not low <= number <= high:
        raise ValidationError(f"{field} must be between {low} and {high}.")
    return number


# ------------------------------------------------------------------ output side
def parse_quiz(raw: str) -> list[dict]:
    """Parse and validate the model's quiz JSON.

    Models sometimes wrap JSON in ```fences``` or add a sentence before it, so we
    extract the outermost {...} first. Raises ValueError if the structure is wrong.
    """
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        raise ValueError("no JSON object found in the model output")
    questions = json.loads(match.group(0)).get("questions")
    if not isinstance(questions, list) or not questions:
        raise ValueError("'questions' must be a non-empty list")

    clean: list[dict] = []
    for i, q in enumerate(questions, start=1):
        if not isinstance(q, dict):
            raise ValueError(f"question {i} must be an object with question, options, answer_index and explanation")
        text = str(q.get("question", "")).strip()
        options = q.get("options")
        answer = q.get("answer_index")
        if not text:
            raise ValueError(f"question {i} has no text")
        if not (isinstance(options, list) and len(options) == 4 and all(isinstance(o, str) and o.strip() for o in options)):
            raise ValueError(f"question {i} must have exactly 4 non-empty options")
        if len({o.strip().casefold() for o in options}) != 4:   # two equal options = no single right answer
            raise ValueError(f"question {i} has duplicate options")
        if isinstance(answer, bool) or not (isinstance(answer, int) and 0 <= answer <= 3):
            raise ValueError(f"question {i} has an invalid answer_index")
        clean.append({"question": text, "options": [o.strip() for o in options],
                      "answer_index": answer, "explanation": str(q.get("explanation", "")).strip()})
    return clean
