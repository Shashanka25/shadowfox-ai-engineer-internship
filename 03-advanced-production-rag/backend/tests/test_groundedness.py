from app.generation.groundedness import check_groundedness, llm_judge
from conftest import FakeLLM

SOURCES = ["The light-dependent reactions take place in the thylakoid membranes of the chloroplast.",
           "The Calvin cycle takes place in the stroma and uses ATP and NADPH to fix carbon dioxide."]


def test_supported_answer_scores_high():
    r = check_groundedness("The light-dependent reactions occur in the thylakoid membranes [1]. "
                           "The Calvin cycle happens in the stroma [2].", SOURCES)
    assert r.score >= 0.9 and not r.unsupported and not r.invalid_citations and r.uncited_sentences == 0


def test_fabricated_claim_is_caught():
    r = check_groundedness("Photosynthesis was invented by Martian colonists during the nineteenth century [1].", SOURCES)
    assert r.score < 0.5 and r.unsupported


def test_citation_to_missing_source_is_flagged_and_penalised():
    r = check_groundedness("The Calvin cycle takes place in the stroma [7].", SOURCES)
    assert r.invalid_citations == [7] and r.score < 0.8


def test_uncited_sentences_are_counted():
    r = check_groundedness("The Calvin cycle takes place in the stroma of the chloroplast.", SOURCES)
    assert r.uncited_sentences == 1 and r.score >= 0.9


def test_wrong_citation_target_lowers_score():
    # statement is about the Calvin cycle (source 2) but cites source 1
    r = check_groundedness("The Calvin cycle uses ATP and NADPH to fix carbon dioxide [1].", SOURCES)
    assert r.score < 0.6


def test_judge_parsing():
    good = FakeLLM(lambda *a: 'Sure: {"supported": false, "unsupported_claims": ["X"]}')
    assert llm_judge(good, "ans", []) == (False, ["X"])
    bad = FakeLLM(lambda *a: "no idea")
    assert llm_judge(bad, "ans", [])[0] is None


def test_citation_after_the_full_stop_belongs_to_the_sentence_before_it():
    r = check_groundedness("The light-dependent reactions occur in the thylakoid membranes. [1] "
                           "The Calvin cycle happens in the stroma. [2]", SOURCES)
    assert r.score == 1 and r.uncited_sentences == 0 and r.total_sentences == 2


def test_wrong_figure_is_unsupported_even_if_the_words_match():
    source = ["A common split is 70% for training, 15% for validation and 15% for testing."]
    assert check_groundedness("A common split is 70% for training [1].", source).score == 1
    wrong = check_groundedness("A common split is 90% for training [1].", source)
    assert wrong.score == 0 and wrong.unsupported


def test_digits_in_names_and_number_words_are_not_false_alarms():
    source = ["The stroma is where carbon dioxide is fixed into glucose. The energy is captured in two molecules."]
    assert check_groundedness("CO2 is fixed into glucose in the stroma [1].", source).score == 1
    assert check_groundedness("The energy is captured in 2 molecules [1].", source).score == 1


def test_sentence_may_combine_the_sources_it_cites():
    r = check_groundedness("Thylakoid membranes host light reactions while stroma hosts Calvin cycle ATP use [1][2].", SOURCES)
    assert r.score == 1


def test_line_that_introduces_a_list_is_not_treated_as_a_claim():
    r = check_groundedness("Here is what happens during both stages, in order:\n"
                           "1. The light-dependent reactions occur in the thylakoid membranes [1].\n"
                           "2. The Calvin cycle happens in the stroma [2].", SOURCES)
    assert r.score == 1 and r.total_sentences == 2 and r.uncited_sentences == 0
    # ... but a made-up list item is still caught, and so is a claim that merely ends in a colon
    assert check_groundedness("The stages are:\n1. Martian colonists built the reactor yesterday [1].", SOURCES).unsupported
    assert check_groundedness("Martian colonists built the reactor yesterday:", SOURCES).unsupported
