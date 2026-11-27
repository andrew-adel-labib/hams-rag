import pytest

from hams_rag.interactive.rewrite import HeuristicRewriter, needs_rewrite
from hams_rag.interactive.service import SessionNotFound


@pytest.mark.parametrize("query,turn,expected", [
    ("كم مدة الضمان على غرف النوم؟", 1, False),            # first turn never rewritten
    ("وكم رسوم التركيب؟", 2, True),                           # Arabic ellipsis marker
    ("And is installation free for basic pieces?", 3, True),  # English "and"
    ("What about it?", 2, True),
    ("ما هي سياسة الاسترجاع للطلبات المتأخرة؟", 2, False),    # standalone
    ("كم سعرها؟", 2, True),                                   # pronoun suffix, short
])
def test_rewrite_gate(query, turn, expected):
    assert needs_rewrite(query, turn) is expected


def test_heuristic_rewriter_carries_topic_within_script(run):
    out = run(HeuristicRewriter().rewrite([("كم مدة الضمان على غرف النوم؟", "")], "وكم رسوم التركيب؟", None))
    assert "غرف" in out and "النوم" in out
    en = run(HeuristicRewriter().rewrite([("كم مدة الضمان على غرف النوم؟", "")], "And the fee?", None))
    assert "غرف" not in en  # no Arabic carried into an English query


def test_multi_turn_with_language_switch(runtime, run):
    p1 = run(runtime.interactive.answer("كم مدة الضمان على غرف النوم؟"))
    sid = p1["session_id"]
    p2 = run(runtime.interactive.answer("وكم رسوم التركيب؟", sid))
    assert p2["turn"] == 2 and p2["citations"] and p2["citations"][0]["doc_id"] == "installation_fees_ar"
    p3 = run(runtime.interactive.answer("What is the SLA for premium support tickets?", sid))
    assert p3["turn"] == 3 and p3["response_language"] == "en"
    session = run(runtime.sessions.get(sid))
    assert [t["language"] for t in session["turns"]] == ["ar", "ar", "en"]


def test_unknown_session(runtime, run):
    with pytest.raises(SessionNotFound):
        run(runtime.interactive.answer("hello", "sess_doesnotexist"))


def test_followups_exclude_asked_and_match_language(runtime, run):
    runtime.kb.store.add_questions([("warranty_ar#1", "ar", "كم مدة ضمان الكنب؟"),
                                    ("warranty_ar#1", "en", "What is the sofa warranty?"),
                                    ("warranty_ar#0", "ar", "كم مدة الضمان على غرف النوم؟")])
    p = run(runtime.interactive.answer("كم مدة الضمان على غرف النوم؟"))
    assert "كم مدة الضمان على غرف النوم؟" not in p["suggested_followups"]
    assert all(not any("a" <= ch.lower() <= "z" for ch in f) for f in p["suggested_followups"])
