from hams_rag.generation.citations import parse_citations, strip_markers
from hams_rag.generation.grounding import (
    answer_language,
    extract_numbers,
    language_drift,
    unsupported_numbers,
    untranslated_terms,
)


def test_renumbering_invalid_and_eastern_markers():
    p = parse_citations("Premium is 1 hour [3]. Standard is 4 hours [1][3]. Bad [9].", 3)
    assert p.text.startswith("Premium is 1 hour [1].") and "[2][1]" in p.text
    assert p.used == [3, 1] and p.invalid == [9]
    ar = parse_citations("الضمان ٥ سنوات [١، ٢].", 2)
    assert ar.used == [1, 2] and ar.sentence_cites[0][1] == [1, 2]


def test_trailing_markers_stay_with_sentence():
    p = parse_citations("Premium is 1 hour. [2] Standard is 4 hours [1].", 3)
    assert p.sentence_cites == [("Premium is 1 hour .", [1]), ("Standard is 4 hours .", [2])]


def test_strip_markers_keeps_text():
    assert strip_markers("Costs 1,200 SAR [1].") == "Costs 1,200 SAR."


def test_numbers_unified_across_scripts():
    assert extract_numbers("٤٬٥٠٠ ريال و 12.0") == {"4500", "12"}
    assert unsupported_numbers("السعر ٤٬٥٠٠ ريال [1]", ["4,500 SAR"]) == []
    assert unsupported_numbers("It is 5,000 SAR [1]", ["4,500 SAR"]) == ["5000"]


def test_language_checks_ignore_copied_codes():
    src = ["مرتبة HMS-MT-500 عليها ضمان"]
    assert answer_language("ضمان مرتبة HMS-MT-500 عشر سنوات [1]", src)[0] == "ar"
    assert not language_drift("ضمان مرتبة HMS-MT-500 عشر سنوات", "ar", src)
    assert language_drift("The warranty is ten years", "ar", src)
    assert untranslated_terms("الضمان warranty عشر سنوات", "ar", src) == ["warranty"]
