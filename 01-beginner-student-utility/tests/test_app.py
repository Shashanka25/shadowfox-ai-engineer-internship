"""Smoke tests that drive the real Streamlit UI headlessly (demo mode)."""
import os
from pathlib import Path

os.environ["LLM_PROVIDER"] = "mock"

from streamlit.testing.v1 import AppTest  # noqa: E402

NOTES = ("Photosynthesis is the process by which green plants make glucose from carbon dioxide and water "
         "using light energy. The Calvin cycle occurs in the stroma and fixes carbon dioxide into glucose.")


APP = Path(__file__).resolve().parent.parent / "app.py"


def fresh():
    return AppTest.from_file(str(APP), default_timeout=30).run()


def test_app_loads_without_exception():
    at = fresh()
    assert not at.exception
    assert at.title[0].value == "StudyMate"


def test_empty_input_shows_warning_not_crash():
    at = fresh()
    at.button[0].click().run()
    assert not at.exception
    assert any("empty" in w.value for w in at.warning)


def test_summarise_flow():
    at = fresh()
    at.text_area[0].set_value(NOTES)
    at.button[0].click().run()
    assert not at.exception
    assert any("Photosynthesis" in m.value for m in at.markdown)


def test_quiz_flow_renders_questions():
    at = fresh()
    at.sidebar.radio[0].set_value("Quiz from notes").run()
    at.text_area[0].set_value(NOTES)
    at.button[0].click().run()
    assert not at.exception
    assert len(at.radio) >= 2  # sidebar radio + at least one quiz question


def test_quiz_check_answers_shows_score():
    at = fresh()
    at.sidebar.radio[0].set_value("Quiz from notes").run()
    at.text_area[0].set_value(NOTES)
    at.button[0].click().run()
    at.radio[1].set_value(at.radio[1].options[0]).run()
    check = [b for b in at.button if b.label == "Check my answers"][0]
    check.click().run()
    assert not at.exception
    assert any("Score:" in sub.value for sub in at.subheader)


def test_notes_survive_switching_tools():
    at = fresh()
    at.text_area[0].set_value(NOTES)
    at.button[0].click().run()
    at.sidebar.radio[0].set_value("Explain a concept").run()
    at.sidebar.radio[0].set_value("Quiz from notes").run()
    assert not at.exception and at.text_area[0].value == NOTES
    at.sidebar.radio[0].set_value("Summarise notes").run()
    assert at.text_area[0].value == NOTES


def test_sample_notes_button_fills_the_box_and_replaces_old_text():
    at = fresh()
    at.text_area[0].set_value(NOTES)
    at.button[0].click().run()
    [b for b in at.button if b.label == "Use these notes"][0].click().run()
    assert not at.exception and at.text_area[0].value.startswith("Photosynthesis is the process")
    assert "limiting factors" in at.text_area[0].value


def test_every_tool_runs_from_the_ui():
    at = fresh()
    at.sidebar.radio[0].set_value("Improve my answer").run()
    at.text_input[0].set_value("Why do leaves look green?")
    at.text_area[0].set_value("Because the chlorophyll does something with green light.")
    at.button[0].click().run()
    assert not at.exception and any("Improved answer" in m.value for m in at.markdown)
    at.sidebar.radio[0].set_value("Explain a concept").run()
    at.text_input[0].set_value("Gradient descent")
    at.button[0].click().run()
    assert not at.exception and any("Gradient descent" in m.value for m in at.markdown)
