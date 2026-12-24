"""End-to-end logic tests of the four tools against the offline demo model."""
import json

import pytest

import tools
from llm_client import LLMClient, LLMConfig, LLMError
from validators import ValidationError

NOTES = ("Photosynthesis is the process by which green plants make glucose from carbon dioxide and water. "
         "The light-dependent reactions occur in the thylakoid membranes of the chloroplast. "
         "The Calvin cycle occurs in the stroma and fixes carbon dioxide into glucose. "
         "Chlorophyll absorbs red and blue light but reflects green light.")


@pytest.fixture
def demo():
    return LLMClient(LLMConfig(provider="mock"))


def test_summarise(demo):
    out = tools.summarise(demo, NOTES, "Bullet points", "Short")
    assert out.startswith("- ")


def test_quiz_shape(demo):
    quiz = tools.generate_quiz(demo, NOTES, 3, "Medium")
    assert 1 <= len(quiz) <= 3
    for q in quiz:
        assert len(q["options"]) == 4 and q["options"][q["answer_index"]]


def test_improve_and_explain(demo):
    assert "## Improved answer" in tools.improve_answer(demo, "Why are leaves green?", "Because of chlorophyll thing.")
    assert "## Simple explanation" in tools.explain_concept(demo, "Gradient descent", "Undergraduate")


def test_validation_blocks_before_api_call():
    class Boom:
        def generate(self, *a):
            raise AssertionError("API must not be called for invalid input")
    with pytest.raises(ValidationError):
        tools.summarise(Boom(), "", "Bullet points", "Short")
    with pytest.raises(ValidationError):
        tools.generate_quiz(Boom(), NOTES, 99, "Easy")
    with pytest.raises(ValidationError):
        tools.explain_concept(Boom(), "ok topic", "Wizard level")


def test_quiz_retries_once_on_bad_json():
    good = {"questions": [{"question": "Q?", "options": ["a", "b", "c", "d"], "answer_index": 1, "explanation": "e"}]}
    replies = iter(["Sorry, here is a quiz: not json", json.dumps(good)])

    class Flaky:
        calls = 0
        def generate(self, system, user):
            Flaky.calls += 1
            return next(replies)

    assert tools.generate_quiz(Flaky(), NOTES, 1, "Easy")[0]["answer_index"] == 1
    assert Flaky.calls == 2


def test_quiz_gives_up_after_second_bad_reply():
    class Bad:
        def generate(self, system, user):
            return "never json"
    with pytest.raises(LLMError, match="usable quiz"):
        tools.generate_quiz(Bad(), NOTES, 2, "Easy")


def test_quiz_retry_tells_the_model_what_was_wrong():
    prompts_seen = []

    class Recorder:
        def generate(self, system, user):
            prompts_seen.append(user)
            return '{"questions": ["just text"]}'
    with pytest.raises(LLMError, match="usable quiz"):
        tools.generate_quiz(Recorder(), NOTES, 1, "Easy")
    assert "question 1 must be an object" in prompts_seen[1]


def test_python_prompts_in_notes_do_not_cut_the_notes_off(demo):
    notes = "Lists hold ordered values in Python.\n>>> x = [1, 2]\n>>>\nTuples are immutable and cannot change after creation."
    assert "Tuples are immutable" in tools.summarise(demo, notes, "Bullet points", "Short")
