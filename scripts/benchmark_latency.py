#!/usr/bin/env python
"""Latency for all three modes: per-stage breakdown, top-k sweeps, corpus scaling, HTTP end-to-end.

    # in-process stage breakdown + sweeps (needs the GPU services for AI modes; mock works on CPU)
    python scripts/benchmark_latency.py --profile finetuned --modes quick_search smart_ai_search interactive
    python scripts/benchmark_latency.py --profile finetuned --sweep-topk --corpus-sizes 1000 10000 100000

    # end-to-end through the running API (includes HTTP, JSON/SSE serialization; client-side TTFT)
    python scripts/benchmark_latency.py --api http://localhost:8000 --modes quick_search smart_ai_search interactive

Reported per mode: time to first retrieved result, TTFT (AI modes), total; avg/p50/p95/p99/max;
per-stage stats; unanswerable (gate) queries separately; cache disabled (cache-hit row separate);
hardware fingerprint, batch/streaming settings and the longest input tested.
Writes results/latency_report.json (+ .md), merged per mode/target.
"""
import argparse
import asyncio
import json
import random
import tempfile
import time
from pathlib import Path

import _bootstrap

from hams_rag.config import load_settings
from hams_rag.utils.hardware import hardware_info, process_rss_mb
from hams_rag.utils.stats import summarize

ROOT = Path(_bootstrap.ROOT)


def load_queries(path: Path) -> list[str]:
    if path.suffix == ".jsonl":
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").split("\n") if l.strip()]
        return [r.get("query") or r.get("question") for r in rows]
    return [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]


def stage_stats(payloads: list[dict]) -> dict:
    stages: dict[str, list[float]] = {}
    for p in payloads:
        for k, v in p["latency_ms"].items():
            stages.setdefault(k, []).append(v)
    return {k: summarize(v) for k, v in stages.items()}


async def inproc_ai(rt, mode, queries, iterations, convs):
    answered, gated = [], []
    for _ in range(iterations):
        if mode == "smart_ai_search":
            for q in queries:
                p = await rt.smart.answer(q, use_cache=False)
                (gated if p.get("not_found_reason") == "retrieval_gate" else answered).append(p)
        else:
            for c in convs:
                sid = None
                for t in c["turns"]:
                    p = await rt.interactive.answer(t["query"], sid)
                    sid = p["session_id"]
                    answered.append(p)
    out = {"answered": {"n": len(answered), "stages_ms": stage_stats(answered)}}
    if gated:
        out["abstained_at_gate"] = {"n": len(gated), "stages_ms": stage_stats(gated)}
    if mode == "smart_ai_search" and queries:
        await rt.smart.answer(queries[0])
        hits = [await rt.smart.answer(queries[0]) for _ in range(20)]
        out["cache_hit_total_ms"] = summarize([h["latency_ms"]["total"] for h in hits])
    return out


async def topk_sweep(rt, queries):
    r = rt.settings.retrieval
    orig = (r.bm25_top_k, r.dense_top_k, r.rerank_top_k)
    rows = []
    for k_ret in (10, 20, 50, 100):
        for k_rr in (5, 10, 20, 40):
            if k_rr > 2 * k_ret:
                continue
            r.bm25_top_k = r.dense_top_k = k_ret
            r.rerank_top_k = k_rr
            per = []
            for q in queries:
                res_t = time.perf_counter()
                await rt.retriever.retrieve(q)
                per.append((time.perf_counter() - res_t) * 1000)
            rows.append({"top_k_retrieved_per_leg": k_ret, "top_k_reranked": k_rr, "retrieval_plus_rerank_ms": summarize(per)})
            print(f"  retrieve={k_ret:<3} rerank={k_rr:<3} p95={rows[-1]['retrieval_plus_rerank_ms']['p95']:.1f} ms")
    r.bm25_top_k, r.dense_top_k, r.rerank_top_k = orig
    return rows


def corpus_scaling(settings, sizes, queries, distractor_path, embedder=None, reranker=None):
    """Quick Search (and, given the models, hybrid retrieval + rerank) latency vs corpus size.

    Reuses the caller's embedder/reranker: a second copy does not fit next to the API and the rewriter
    on a 16 GB T4 (CUDA OOM on Kaggle)."""
    with_dense = embedder is not None
    from hams_rag.index.chunk_store import ChunkStore
    from hams_rag.index.dense import DenseIndex
    from hams_rag.index.keyword import KeywordIndex
    from hams_rag.ingest.chunker import split_sentences
    from hams_rag.knowledge_base import KnowledgeBase
    from hams_rag.schema import Chunk
    from hams_rag.search.hybrid import HybridRetriever

    base = list(KnowledgeBase(settings).store.iter_chunks())
    rng = random.Random(13)
    if distractor_path and Path(distractor_path).exists():
        rows = [json.loads(l) for l in Path(distractor_path).read_text(encoding="utf-8").split("\n") if l.strip()]
        texts = [r.get("text") or r.get("positive") for r in rows]
        source = str(distractor_path)
    else:
        sents = [s for c in base for s in split_sentences(c.text)]
        texts = [" ".join(rng.choice(sents) for _ in range(4)) + f" {rng.randint(1, 99999)}" for _ in range(2000)]
        source = "synthetic_recombined (use --distractors for real passages)"
    out = []
    for size in sizes:
        with tempfile.TemporaryDirectory() as tmp:
            store, kw = ChunkStore(Path(tmp) / "kb.sqlite"), KeywordIndex(Path(tmp) / "kw")
            extra = [Chunk(f"d#{i}", f"d{i // 50}", i % 50, "", "", texts[i % len(texts)], None, "unknown", "distractor")
                     for i in range(max(0, size - len(base)))]
            chunks = base + extra
            dense = None
            if with_dense:
                vs = settings.vector_store.model_copy(update={"collection": f"latency_scaling_{size}"})
                dense = DenseIndex(vs, embedder, Path(tmp) / "qdrant", Path(tmp), batch_size=64)
                dense.reset()
            for i in range(0, len(chunks), 5000):
                batch = chunks[i:i + 5000]
                docs = {}
                for c in batch:
                    docs.setdefault(c.doc_id, []).append(c)
                for d, cs in docs.items():
                    store.upsert_document(d, "", "", "x", "-", cs)
                kw.replace_documents([], batch)
                if dense:
                    dense.replace_documents([], batch)
            from hams_rag.search.quick import QuickSearchService

            quick = QuickSearchService(kw, store, settings)
            q_lat = [quick.search(q, 10).latency_ms["total"] for q in queries for _ in range(3)]
            row = {"corpus_chunks": len(chunks), "distractors": source, "quick_search_ms": summarize(q_lat)}
            if dense:
                hy = HybridRetriever(kw, dense, store, reranker, settings)

                async def go(retriever):
                    lat = []
                    for q in queries:
                        t0 = time.perf_counter()
                        await retriever.retrieve(q)
                        lat.append((time.perf_counter() - t0) * 1000)
                    return lat

                row["retrieval_plus_rerank_ms"] = summarize(asyncio.run(go(hy)))
                if settings.vector_store.backend == "qdrant":
                    dense.client.delete_collection(dense.collection)
            out.append(row)
            print(f"  corpus={len(chunks):>7} quick p95={row['quick_search_ms']['p95']:.2f} ms"
                  + (f" | retrieval+rerank p95={row['retrieval_plus_rerank_ms']['p95']:.1f} ms" if dense else ""))
            store.close()
    return out


async def http_mode(api, mode, queries, convs, iterations, warmup):
    import httpx

    client_ttft, client_total, server, failures = [], [], [], 0
    async with httpx.AsyncClient(base_url=api, timeout=60) as c:
        async def one(query, session=None):
            body = {"mode": mode, "query": query, "stream": mode != "quick_search", "session_id": session,
                    "no_cache": True}
            t0 = time.perf_counter()
            if mode == "quick_search":
                r = await c.post("/v1/search", json=body)
                r.raise_for_status()
                return (time.perf_counter() - t0) * 1000, None, r.json()
            first, final = None, None
            async with c.stream("POST", "/v1/search", json=body) as r:
                r.raise_for_status()
                event = None
                async for line in r.aiter_lines():
                    if line.startswith("event:"):
                        event = line[6:].strip()
                    elif line.startswith("data:"):
                        if event == "token" and first is None:
                            first = (time.perf_counter() - t0) * 1000
                        if event == "final":
                            final = json.loads(line[5:])
            return (time.perf_counter() - t0) * 1000, first, final

        work = [(q, None) for q in queries] if mode != "interactive" else None
        for q in (queries[:warmup] if queries else []):
            try:
                await one(q)
            except Exception:
                pass
        for _ in range(iterations):
            if mode == "interactive":
                for conv in convs:
                    sid = None
                    for t in conv["turns"]:
                        try:
                            tot, ttft, p = await one(t["query"], sid)
                            sid = p["session_id"]
                            client_total.append(tot)
                            if ttft:
                                client_ttft.append(ttft)
                            server.append(p)
                        except Exception:
                            failures += 1
            else:
                for q, _ in work:
                    try:
                        tot, ttft, p = await one(q)
                        client_total.append(tot)
                        if ttft:
                            client_ttft.append(ttft)
                        server.append(p)
                    except Exception:
                        failures += 1
    return {"client_total_ms": summarize(client_total), "client_ttft_ms": summarize(client_ttft),
            "server_stages_ms": stage_stats([p for p in server if p and "latency_ms" in p]), "failures": failures,
            "no_cache": True}


def _settings_md(st: dict) -> list[str]:
    r = st.get("retrieval", {})
    ch = st.get("chunking", {})
    return [
        f"- Profile `{st.get('profile')}`; answer cache off for in-process runs; HTTP runs send `no_cache`.",
        f"- Retrieval: BM25 top {r.get('bm25_top_k')} + dense top {r.get('dense_top_k')} per leg, RRF k={r.get('rrf_k')}"
        f" (weights dense {r.get('dense_weight')} / BM25 {r.get('bm25_weight')}), rerank top {r.get('rerank_top_k')},"
        f" final top {r.get('final_top_k')} passed to the LLM.",
        f"- Context budget: {r.get('context_token_budget')} tokens in total, {r.get('per_chunk_token_budget')} per chunk;"
        f" answer cap {st.get('llm_max_tokens')} tokens.",
        f"- Batching: one query per request; the reranker scores all {r.get('rerank_top_k')} candidates of a query"
        f" in one batch; vLLM batches concurrent requests continuously.",
        f"- Streaming: {st.get('streaming')} (TTFT = first answer token at the client).",
        f"- Chunking: {ch.get('target_words')} target / {ch.get('max_words')} max words, {ch.get('overlap_words')} overlap.",
        f"- Maximum input length tested: {st.get('longest_query_chars')} characters"
        + (f" (\"{st['longest_query']}\")" if st.get("longest_query") else "") + ".",
        f"- Benchmark process memory (RSS): {st.get('process_rss_mb')} MB.",
    ]


def to_md(report: dict) -> str:
    """Markdown view of a latency JSON (also: python scripts/benchmark_latency.py --render FILE.json)."""
    lines = ["# Latency report", "", f"Hardware: `{json.dumps(report.get('hardware', {}))}`", "",
             "All values in milliseconds; `n` = measured requests (warm-up excluded).", ""]
    if isinstance(report.get("settings"), dict):
        lines += ["## Settings", "", *_settings_md(report["settings"]), ""]
    for key, r in report.items():
        if key in ("hardware", "settings") or not isinstance(r, dict):
            continue
        lines += [f"## {key}", ""]
        answered = r.get("answered", {})
        stages = r.get("stages_ms") or answered.get("stages_ms") or r.get("server_stages_ms") or {}
        if r.get("client_total_ms"):
            ct, tt = r["client_total_ms"], r.get("client_ttft_ms", {})
            lines.append(f"Client end-to-end (n={ct.get('n')}): avg {ct.get('avg')} · p50 {ct.get('p50')} · "
                         f"p95 {ct.get('p95')} · p99 {ct.get('p99')} · max {ct.get('max')} ms"
                         + (f"; client TTFT p95 {tt.get('p95')} ms" if tt.get("n") else "")
                         + f"; failures {r.get('failures', 0)}")
            lines.append("")
        gate = r.get("abstained_at_gate")
        if isinstance(gate, dict) and gate.get("n"):
            tot = gate.get("stages_ms", {}).get("total", {})
            lines.append(f"Answered: n={answered.get('n')}. Abstained at the relevance gate (no LLM call): "
                         f"n={gate.get('n')}, total p95 {tot.get('p95')} ms.")
            lines.append("")
        if stages:
            lines += ["| Stage | n | avg | p50 | p95 | p99 | max |", "|---|---|---|---|---|---|---|"]
            for st, v in stages.items():
                lines.append(f"| {st} | {v.get('n')} | {v.get('avg')} | {v.get('p50')} | {v.get('p95')} | "
                             f"{v.get('p99')} | {v.get('max')} |")
            lines.append("")
        if r.get("topk_sweep"):
            lines += ["Latency vs top-k (retrieval + rerank, p95 ms):", "",
                      "| Retrieved per leg | Reranked | p95 ms |", "|---|---|---|"]
            for sw in r["topk_sweep"]:
                lines.append(f"| {sw['top_k_retrieved_per_leg']} | {sw['top_k_reranked']} | "
                             f"{sw['retrieval_plus_rerank_ms']['p95']} |")
            lines.append("")
        if r.get("corpus_scaling"):
            lines += ["Latency vs corpus size (p95 ms):", "",
                      "| Chunks | Quick Search | Retrieval + rerank |", "|---|---|---|"]
            for cs in r["corpus_scaling"]:
                rr = cs.get("retrieval_plus_rerank_ms", {}).get("p95", "-")
                lines.append(f"| {cs['corpus_chunks']} | {cs['quick_search_ms']['p95']} | {rr} |")
            lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--modes", nargs="*", default=["quick_search"])
    ap.add_argument("--queries", default="data/test.jsonl")
    ap.add_argument("--max-queries", type=int, default=200)
    ap.add_argument("--iterations", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--sweep-topk", action="store_true")
    ap.add_argument("--corpus-sizes", type=int, nargs="*", default=[])
    ap.add_argument("--distractors", default=None, help="jsonl with 'text' (e.g. data/public/miracl_ar_train.jsonl)")
    ap.add_argument("--api", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--render", default=None, help="only rewrite the .md next to an existing latency JSON")
    args = ap.parse_args()
    if args.render:
        src = Path(args.render)
        src.with_suffix(".md").write_text(to_md(json.loads(src.read_text(encoding="utf-8"))), encoding="utf-8")
        return

    settings = load_settings(profile=args.profile)
    settings.cache.enabled = False
    qpath = ROOT / args.queries
    if not qpath.exists():
        qpath = ROOT / "demo" / "sample_queries.txt"
    queries = load_queries(qpath)[: args.max_queries]
    convs_path = ROOT / "data" / "conversations_test.jsonl"
    convs = [json.loads(l) for l in convs_path.read_text(encoding="utf-8").split("\n") if l.strip()] if convs_path.exists() else []
    longest = max(queries, key=len) if queries else ""
    report = {"hardware": hardware_info()}
    target = "http" if args.api else "inprocess"
    out = Path(args.out) if args.out else settings.paths.results_dir / "latency_report.json"

    def save() -> None:
        """Merge into --out after every stage, so a late failure keeps what was already measured."""
        report["settings"] = {"profile": settings.profile, "llm_max_tokens": settings.llm.max_tokens,
                              "retrieval": settings.retrieval.model_dump(), "streaming": "server-sent events",
                              "chunking": settings.chunking.model_dump(), "longest_query_chars": len(longest),
                              "longest_query": longest[:300], "process_rss_mb": process_rss_mb()}
        out.parent.mkdir(parents=True, exist_ok=True)
        merged = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
        merged.update(report)
        out.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
        out.with_suffix(".md").write_text(to_md(merged), encoding="utf-8")

    if args.api:
        for mode in args.modes:
            r = asyncio.run(http_mode(args.api, mode, queries, convs, args.iterations, args.warmup))
            report[f"{mode}@http"] = r
            print(f"{mode:<16} HTTP p95={r['client_total_ms'].get('p95')} ms  TTFT p95={r['client_ttft_ms'].get('p95')}  failures={r['failures']}")
            save()
    else:
        from hams_rag.runtime import Runtime

        ai = any(m != "quick_search" for m in args.modes) or args.sweep_topk
        rt = Runtime(settings, with_ai=ai)
        for mode in args.modes:
            if mode == "quick_search":
                payloads = []
                for q in queries[: args.warmup]:
                    rt.quick.search(q, 10)
                for _ in range(args.iterations):
                    for q in queries:
                        t0 = time.perf_counter_ns()
                        p = rt.quick.search(q, 10)
                        p.model_dump_json()
                        d = p.model_dump()
                        d["latency_ms"]["end_to_end_incl_serialization"] = (time.perf_counter_ns() - t0) / 1e6
                        payloads.append(d)
                report[f"quick_search@{target}"] = {"n": len(payloads), "stages_ms": stage_stats(payloads)}
                print(f"quick_search     p95={report[f'quick_search@{target}']['stages_ms']['total']['p95']} ms")
                save()
            else:
                r = asyncio.run(inproc_ai(rt, mode, queries, args.iterations, convs))
                report[f"{mode}@{target}"] = r
                st = r["answered"]["stages_ms"]
                print(f"{mode:<16} total p95={st.get('total', {}).get('p95')} TTFT p95={st.get('time_to_first_token', {}).get('p95')}"
                      f" rewrite p95={st.get('query_rewrite', {}).get('p95')}")
                save()
        if args.sweep_topk:
            print("top-k sweep:")
            report.setdefault(f"smart_ai_search@{target}", {})["topk_sweep"] = asyncio.run(topk_sweep(rt, queries[:50]))
            save()
        if args.corpus_sizes:
            print("corpus scaling:")
            report["corpus_scaling"] = {"corpus_scaling": corpus_scaling(
                settings, args.corpus_sizes, queries[:50], args.distractors,
                rt.embedder if ai else None, rt.reranker if ai else None)}
    save()
    print(f"written {out}")


if __name__ == "__main__":
    main()
