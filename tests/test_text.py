from retrace.text import clean_markup, normalize_answer, split_sentences, stem, tokenize


def test_tokenize_drops_stopwords_and_stems():
    assert tokenize("The employees are receiving their laptops") == ["employee", "receiv", "laptop"]


def test_tokenize_keeps_numbers_and_codes():
    assert "401" in tokenize("the 401(k) plan")
    assert "m5" in tokenize("managers at level M5")


def test_stem_is_conservative():
    assert stem("policies") == "policy"
    assert stem("class") == "class"
    assert stem("bus") == "bus"
    assert stem("12") == "12"


def test_normalize_answer():
    assert normalize_answer("The  1,500 US-dollars!") == "1500 us dollars"


def test_split_sentences_keeps_offsets():
    text = "# Title\n\nFirst one. Second, e.g. this one.\n- a list item here\n"
    spans = split_sentences(text)
    assert [s.text for s in spans] == [
        "# Title",
        "First one.",
        "Second, e.g. this one.",
        "- a list item here",
    ]
    for s in spans:
        assert text[s.start : s.end] == s.text


def test_clean_markup():
    assert clean_markup("- **Bold** item") == "Bold item"
    assert clean_markup("## Heading") == "Heading"
