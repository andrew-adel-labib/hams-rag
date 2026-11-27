from hams_rag.text.normalize import normalize_for_dense, normalize_for_search


def test_tashkeel_and_tatweel_removed():
    assert normalize_for_search("مَـــدَّةُ الضَّمَانِ") == "مده الضمان"


def test_alef_ya_ta_marbuta_folding():
    assert normalize_for_search("إسترجاع أسعار آلة مستشفى مدينة") == "استرجاع اسعار اله مستشفي مدينه"


def test_eastern_and_persian_digits():
    assert normalize_for_search("١٤ يوماً و۲۵") == "14 يوما و25"


def test_thousands_and_arabic_decimal_separators():
    assert normalize_for_search("٤٬٥٠٠ و 1,250.50 و ١٢٫٥") == "4500 و 1250.50 و 12.5"
    assert normalize_for_search("1,2,3") == "1,2,3"  # not a thousands pattern


def test_presentation_forms_and_invisible_chars():
    # U+FEFB = lam-alef ligature (PDF extraction artefact); U+200F = RLM
    assert normalize_for_search("\uFEFB\u200Fسعر") == "لاسعر"


def test_dense_normalization_keeps_orthography():
    assert normalize_for_dense("مَدينة إسترجاع ١٤") == "مدينة إسترجاع 14"


def test_arabic_punctuation():
    assert normalize_for_search("كم؟ نعم، لا؛") == "كم? نعم, لا;"
