from hams_rag.text.analyzer import analyze, query_terms
from hams_rag.text.stemmers import light10


def test_definite_article_and_prefix_variants_share_stem():
    stems = {analyze(w).stems[0] for w in ["الاسترجاع", "استرجاع", "والاسترجاع", "للاسترجاع", "بالاسترجاع"]}
    assert len(stems) == 1


def test_plural_and_feminine_variants():
    assert light10("طلبات") == light10("الطلبات") == "طلب"
    assert analyze("غرفة").stems == analyze("الغرف").stems
    assert analyze("الضمان").stems == analyze("ضمان").stems  # Snowball fails this one


def test_tanween_alef():
    assert analyze("يوماً").stems == analyze("يوم").stems


def test_script_split_for_code_switching():
    a = analyze("أبغى أعرف الـpricing حق الباقة")
    assert "price" in a.stems and "ابغي" not in a.exact  # dialect filler removed


def test_numbers_unified_across_scripts():
    assert analyze("١٬٢٥٠ ريال").exact[0] == analyze("1,250 SAR").exact[0] == "1250"


def test_codes_joined_and_kept_out_of_positions():
    a = analyze("Model HMS-BR-220 bed")
    assert a.codes == ["hmsbr220"]
    assert "hmsbr220" not in a.exact
    assert analyze("hmsbr220").codes == ["hmsbr220"]


def test_negations_are_not_stopwords():
    assert "لا" in analyze("لا يمكن استرجاع").exact
    assert "non" in analyze("non refundable").exact and "not" in analyze("not refundable").exact


def test_stopword_only_query_is_empty():
    assert query_terms("ما هي").is_empty
