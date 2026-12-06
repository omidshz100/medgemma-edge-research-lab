from evaluation.normalize import extract_option_letter, extract_yes_no_maybe, normalize_text
from evaluation.similarity import jaccard, rouge_l, token_f1


def test_answer_line_wins():
    text = "The differential is broad.\nAnswer: C\nBecause of the murmur."
    assert extract_option_letter(text) == "C"


def test_leading_letter():
    assert extract_option_letter("B. mitral stenosis") == "B"


def test_missing_letter_is_invalid():
    assert extract_option_letter("I am not sure about this case.") is None


def test_conflicting_yes_no_is_invalid():
    assert extract_yes_no_maybe("yes, but also no") is None
    assert extract_yes_no_maybe("The label is yes.") == "yes"


def test_normalize_text():
    assert normalize_text("  Hello, World! ") == "hello, world"


def test_similarity_identical_tokens():
    assert token_f1("chest pain", "chest pain") == 1
    assert jaccard("chest pain", "chest pain") == 1
    assert rouge_l("acute chest pain", "acute chest pain") == 1


def test_similarity_does_not_invent_a_score_for_empty_text():
    assert token_f1("", "pain") == 0
    assert rouge_l("", "pain") is None
