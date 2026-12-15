from src.detect.detect_infer import RAW_DIR, has_fuzzy_verlan, load_verlan_set, tokenize_basic


def test_lexicon_matches():
    lexicon = load_verlan_set(RAW_DIR / "GazetteerEntries.xlsx")
    assert "tebi" not in lexicon
    assert "meuf" in lexicon
    assert has_fuzzy_verlan(tokenize_basic("Je parle avec ma MEUF"), lexicon)
    assert not has_fuzzy_verlan(tokenize_basic("Salut mon pote"), lexicon)


def test_fuzzy_match_checks_character_reversal():
    assert has_fuzzy_verlan(["fuem"], {"meuf"})
