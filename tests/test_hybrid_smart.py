from hams_rag.search.hybrid import estimate_tokens, rrf_fuse, trim_to_budget


def test_rrf_rewards_agreement_and_is_deterministic():
    fused = rrf_fuse({"bm25": ["a", "b", "c"], "dense": ["b", "d", "a"]}, {}, k=60)
    assert [cid for cid, _ in fused][:2] == ["b", "a"]
    assert fused == rrf_fuse({"bm25": ["a", "b", "c"], "dense": ["b", "d", "a"]}, {}, k=60)


def test_trim_keeps_whole_relevant_sentences():
    text = "Intro sentence. " + " ".join(f"Filler {i} about chairs." for i in range(80)) + " The premium SLA is 1 hour."
    out = trim_to_budget(text, {"premium", "sla"}, budget=40)
    assert "premium SLA is 1 hour" in out and estimate_tokens(out) <= 60 and out.startswith("Intro")


def test_hybrid_cross_lingual_and_gate(runtime, run):
    res = run(runtime.retriever.retrieve("What is the SLA for premium support tickets?"))
    assert not res.abstain and res.selected[0].chunk.chunk_id == "sla_support_en#2"
    assert res.selected[0].relevance > 0.5
    ood = run(runtime.retriever.retrieve("Who won the football match yesterday?"))
    assert ood.abstain


def test_smart_answer_citations_and_grounding(runtime, run):
    p = run(runtime.smart.answer("ما هي سياسة الاسترجاع للطلبات المتأخرة؟", use_cache=False))
    assert not p["not_found"] and p["response_language"] == "ar"
    assert p["citations"][0]["doc_id"] == "policy_returns_ar" and p["citations"][0]["page"] == 2
    assert p["grounding"]["unsupported_numbers"] == [] and not p["grounding"]["language_drift"]
    assert "[1]" in p["answer"]


def test_smart_not_found_skips_llm(runtime, run):
    p = run(runtime.smart.answer("Who won the football match yesterday?", use_cache=False))
    assert p["not_found"] and p["not_found_reason"] == "retrieval_gate" and p["citations"] == []
    assert "generation_total" not in p["latency_ms"]


def test_smart_cache_hit(runtime, run):
    q = "What is the SLA for premium support tickets?"
    first = run(runtime.smart.answer(q))
    second = run(runtime.smart.answer(q))
    assert second.get("cache_hit") and second["answer"] == first["answer"]


def test_smart_degrades_when_llm_fails(runtime, run):
    class Broken:
        model_id = "broken"

        async def stream_chat(self, *a, **k):
            raise ConnectionError("vLLM down")
            yield  # pragma: no cover

    runtime.smart.llm = Broken()
    p = run(runtime.smart.answer("What is the SLA for premium support tickets?", use_cache=False))
    assert p["degraded"] and p["citations"]


def test_streaming_hides_not_found_sentinel(runtime, run):
    class Sentinel:
        model_id = "sentinel"

        async def stream_chat(self, *a, **k):
            for t in ["NOT", "_FO", "UND"]:
                yield t

    runtime.smart.llm = Sentinel()

    async def collect():
        return [ev async for ev in runtime.smart.run("What is the SLA for premium support tickets?", use_cache=False)]

    events = run(collect())
    tokens = "".join(e["data"] for e in events if e["event"] == "token")
    assert "NOT_FOUND" not in tokens and events[-1]["data"]["not_found_reason"] == "model"
