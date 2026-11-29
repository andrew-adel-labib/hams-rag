import json

from fastapi.testclient import TestClient

from hams_rag.api.app import create_app
from tests.conftest import SAMPLE_DOCS


def _client(mock_settings):
    from hams_rag.knowledge_base import KnowledgeBase
    from hams_rag.models.embedder import build_embedder

    KnowledgeBase(mock_settings, build_embedder(mock_settings.embedder)).ingest_path(SAMPLE_DOCS)
    return TestClient(create_app(mock_settings))


def _sse(text: str) -> list[tuple[str, object]]:
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def test_quick_and_health(mock_settings):
    with _client(mock_settings) as c:
        h = c.get("/health").json()
        assert h["status"] == "ok" and h["modes"] == {"quick_search": True, "smart_ai_search": True, "interactive": True}
        r = c.post("/v1/search", json={"mode": "quick_search", "query": "ضمان غرف النوم", "top_k": 3})
        assert r.status_code == 200 and "X-Process-Time-Ms" in r.headers and "X-Request-Id" in r.headers
        assert r.json()["results"][0]["doc_id"] == "warranty_ar"
        assert "غرف" in r.text  # Arabic not \\u-escaped


def test_smart_json_and_sse(mock_settings):
    with _client(mock_settings) as c:
        p = c.post("/v1/search", json={"mode": "smart_ai_search", "query": "What is the SLA for premium support tickets?"}).json()
        assert p["mode"] == "smart_ai_search" and p["language_detected"] == "en"
        assert "1 hour" in p["answer"] and p["citations"][0]["chunk_id"] == "sla_support_en#2"
        assert {"retrieval", "rerank", "time_to_first_token", "generation_total", "total"} <= set(p["latency_ms"])
        r = c.post("/v1/search", json={"mode": "smart_ai_search", "query": "كم مدة الضمان على غرف النوم؟", "stream": True})
        assert r.headers["content-type"].startswith("text/event-stream")
        events = _sse(r.text)
        kinds = [e for e, _ in events]
        assert kinds[0] == "meta" and kinds[-1] == "final" and "token" in kinds
        streamed = "".join(d for e, d in events if e == "token")
        assert streamed.strip() and events[-1][1]["citations"]


def test_interactive_sessions(mock_settings):
    with _client(mock_settings) as c:
        p1 = c.post("/v1/search", json={"mode": "interactive", "query": "كم مدة الضمان على غرف النوم؟"}).json()
        sid = p1["session_id"]
        assert sid.startswith("sess_") and p1["turn"] == 1 and p1["rewrite_skipped"]
        p2 = c.post("/v1/search", json={"mode": "interactive", "query": "وكم رسوم التركيب؟", "session_id": sid}).json()
        assert p2["turn"] == 2 and not p2["rewrite_skipped"] and p2["query_rewritten"] != p2["query"]
        assert "suggested_followups" in p2 and "query_rewrite" in p2["latency_ms"]
        assert len(c.get(f"/v1/sessions/{sid}").json()["turns"]) == 2
        assert c.post("/v1/search", json={"mode": "interactive", "query": "x", "session_id": "sess_missing"}).status_code == 404
        assert c.delete(f"/v1/sessions/{sid}").json()["deleted"] is True


def test_ingest_delete_and_debug(mock_settings, tmp_path):
    with _client(mock_settings) as c:
        f = tmp_path / "loyalty_en.txt"
        f.write_text("Loyalty program: members earn 3 points per SAR 10 spent.", encoding="utf-8")
        up = c.post("/v1/ingest", files=[("files", ("loyalty_en.txt", f.read_bytes(), "text/plain"))]).json()
        assert up["files"][0]["status"] == "added"
        assert c.post("/v1/search", json={"query": "loyalty points"}).json()["results"][0]["doc_id"] == "loyalty_en"
        dbg = c.get("/v1/debug/retrieval", params={"query": "loyalty points"}).json()
        assert dbg["dense"][0]["chunk_id"].startswith("loyalty_en")  # new doc is in the vector index too
        bad = c.post("/v1/ingest", files=[("files", ("x.exe", b"MZ", "application/octet-stream"))]).json()
        assert bad["files"][0]["status"] == "skipped"
        assert c.delete("/v1/documents/loyalty_en").status_code == 200


def test_quick_only_deployment(settings, kb):
    with TestClient(create_app(settings)) as c:
        assert c.post("/v1/search", json={"mode": "smart_ai_search", "query": "x"}).status_code == 503
        assert c.post("/v1/search", json={"query": "ضمان"}).status_code == 200


def test_no_cache_bypasses_the_answer_cache(mock_settings):
    # Benchmarks send no_cache so repeated test queries measure retrieval + generation, not cache hits
    mock_settings.cache.enabled = True
    q = {"mode": "smart_ai_search", "query": "What is the SLA for premium support tickets?"}
    with _client(mock_settings) as c:
        assert not c.post("/v1/search", json=q).json().get("cache_hit")
        assert c.post("/v1/search", json=q).json().get("cache_hit") is True
        assert not c.post("/v1/search", json={**q, "no_cache": True}).json().get("cache_hit")
        sid = c.post("/v1/search", json={"mode": "interactive", "query": "كم مدة الضمان؟", "no_cache": True}).json()["session_id"]
        p = c.post("/v1/search", json={"mode": "interactive", "query": "وكم رسوم التركيب؟", "session_id": sid,
                                        "no_cache": True}).json()
        assert p["turn"] == 2 and p["answer"]
