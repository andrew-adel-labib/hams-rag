import pytest

CASES = [
    ("ما هي سياسة الاسترجاع للطلبات المتأخرة؟", "policy_returns_ar#2"),
    ("What is the SLA for premium support tickets?", "sla_support_en#2"),
    ("أبغى أعرف الـ pricing حق الباقة المؤسسية", "pricing_plans_mixed#1"),
    ("كم مدة الضمان على غرف النوم؟", "warranty_ar#0"),
    ("مَا هِيَ مُدَّةُ الإسْتِرْجَاعِ", "policy_returns_ar#1"),          # diacritics + hamza variant
    ("HMS-MT-500 warranty", "warranty_ar#2"),                         # product code, cross-script
    ("hmsmt500", "warranty_ar#2"),                                    # joined code form
    ("Enterprise plan 4500", "pricing_plans_mixed#1"),                # Western digits vs ٤٬٥٠٠
    ("Is delivery free in Jeddah for 1500 SAR orders?", "delivery_en#1"),  # confuser: Riyadh
    ("Standard tier first response time", "sla_support_en#1"),        # confuser: Premium
    ("Tabby instalments payment methods", "faq_general_en#0"),        # HTML source
]


@pytest.mark.parametrize("query,expected", CASES)
def test_top1(quick, query, expected):
    resp = quick.search(query, top_k=5)
    assert resp.results, query
    assert resp.results[0].chunk_id == expected, [r.chunk_id for r in resp.results]


def test_payload_shape_and_latency(quick):
    resp = quick.search("سياسة الاسترجاع", top_k=3)
    assert resp.mode == "quick_search" and resp.language_detected == "ar"
    hit = resp.results[0]
    assert hit.doc_id == "policy_returns_ar" and hit.page is not None and hit.source.endswith(".pdf")
    assert {"preprocessing", "search", "postprocessing", "total"} <= set(resp.latency_ms)
    assert resp.latency_ms["total"] < 100


def test_snippet_contains_answer_sentence(quick):
    snippet = quick.search("Premium first response SLA", top_k=1).results[0].snippet
    assert "1 hour" in snippet


def test_empty_and_stopword_queries(quick):
    assert quick.search("ما هي", top_k=5).results == []
    assert quick.search("zzzzqqq", top_k=5).results == []
