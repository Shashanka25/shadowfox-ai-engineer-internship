import pytest

from validators import (ValidationError, parse_quiz, validate_choice, validate_int,
                        validate_text)

GOOD = "Photosynthesis converts light energy into chemical energy stored as glucose in plants."


def test_empty_and_whitespace_rejected():
    for bad in ("", "   \n\t ", None):
        with pytest.raises(ValidationError, match="empty"):
            validate_text(bad, "Your notes")


def test_too_short_and_too_long():
    with pytest.raises(ValidationError, match="too short"):
        validate_text("hi there", min_chars=20)
    with pytest.raises(ValidationError, match="too long"):
        validate_text("word " * 5000, max_chars=100)


def test_gibberish_rejected():
    with pytest.raises(ValidationError, match="readable"):
        validate_text("!!!! #### $$$$ %%%% ^^^^ &&&& **** ((((")


def test_good_text_and_other_scripts_pass():
    assert validate_text(GOOD) == GOOD
    telugu = "కిరణజన్య సంయోగక్రియ అనేది మొక్కలు ఆహారం తయారు చేసే ప్రక్రియ"
    assert validate_text(telugu) == telugu


def test_single_word_topic_allowed_when_configured():
    assert validate_text("Photosynthesis", min_chars=3, min_words=1) == "Photosynthesis"


def test_choice_and_int():
    assert validate_choice("Easy", ["Easy", "Hard"], "difficulty") == "Easy"
    with pytest.raises(ValidationError):
        validate_choice("Impossible", ["Easy", "Hard"], "difficulty")
    assert validate_int(5, 1, 10, "n") == 5
    for bad in (0, 11, "abc"):
        with pytest.raises(ValidationError):
            validate_int(bad, 1, 10, "n")


QUIZ = ('{"questions":[{"question":"Where is the Calvin cycle?","options":["Stroma","Thylakoid","Nucleus","Vacuole"],'
        '"answer_index":0,"explanation":"It runs in the stroma."}]}')


def test_parse_quiz_handles_fences_and_chatter():
    assert parse_quiz(QUIZ)[0]["answer_index"] == 0
    assert parse_quiz("Sure! Here you go:\n```json\n" + QUIZ + "\n```")[0]["question"].startswith("Where")


@pytest.mark.parametrize("bad", [
    "no json here",
    '{"questions": []}',
    '{"questions":[{"question":"Q","options":["a","b","c"],"answer_index":0}]}',
    '{"questions":[{"question":"Q","options":["a","b","c","d"],"answer_index":7}]}',
])
def test_parse_quiz_rejects_bad_structure(bad):
    with pytest.raises(ValueError):
        parse_quiz(bad)


@pytest.mark.parametrize("bad", [
    '{"questions": ["What is X?"]}',
    '{"questions":[{"question":"Q","options":["a","A ","b","c"],"answer_index":0}]}',
    '{"questions":[{"question":"Q","options":["a","b","c","d"],"answer_index":true}]}',
])
def test_parse_quiz_rejects_unusable_questions_without_crashing(bad):
    with pytest.raises(ValueError):
        parse_quiz(bad)
