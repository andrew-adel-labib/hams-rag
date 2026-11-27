#!/usr/bin/env python
"""Retrieval quality on the held-out TEST set, per mode, per language bucket and per slice.

    python scripts/benchmark_retrieval.py --profile base        # BEFORE fine-tuning
    python scripts/benchmark_retrieval.py --profile finetuned   # AFTER
    HAMS_PROFILE=mock python scripts/benchmark_retrieval.py --profile mock   # CPU smoke

Configurations (the exact serving code paths):
  bm25           = Quick Search engine (Tantivy BM25 + Arabic/English analysis)
  dense          = embedding model + Qdrant
  hybrid         = BM25 || dense -> RRF
  hybrid_rerank  = hybrid -> cross-encoder (= Smart AI Search retrieval)
  interactive_*  = conversation test turns: raw follow-up | rewriter output | gold rewrite
Metrics: Recall@1/5/10/20, Hit@1/5/10/20, MRR@10, nDCG@10 (+95% bootstrap CI on key metrics).
Buckets: ar, en, mixed, dialect, xl_ar2en, xl_en2ar, plus `cross_lingual` (both directions).
Slices: numeric, long, confuser, negation. Optional out-of-domain: MIRACL-ar dev (--miracl).
Per-query results are saved so compare_before_after.py can run paired significance tests.
"""
import argparse
import asyncio
import json
import time
from collections import defaultdict
from pathlib import Path

import _bootstrap

from hams_rag.config import load_settings
from hams_rag.eval.metrics import aggregate, query_metrics
from hams_rag.runtime import Runtime
from hams_rag.training.common import read_jsonl

ROOT = Path(_bootstrap.ROOT)
MODES = ["bm25", "dense", "hybrid", "hybrid_rerank"]
SLICES = ["numeric", "long", "confuser", "negation"]


def group_report(rows: list[dict]) -> dict:
    by_bucket, by_slice = defaultdict(list), defaultdict(list)
    for r in rows:
        by_bucket[r["bucket"]].append(r["m"])
        if r["bucket"] in ("xl_ar2en", "xl_en2ar"):
            by_bucket["cross_lingual"].append(r["m"])
        for t in r["tags"]:
            if t in SLICES:
                by_slice[t].append(r["m"])
    buckets = {b: aggregate(v) for b, v in sorted(by_bucket.items())}
    macro_keys = [b for b in buckets if b != "cross_lingual"]
    macro = {k: round(sum(buckets[b][k] for b in macro_keys) / len(macro_keys), 4)
             for k in ("recall@5", "mrr@10", "ndcg@10")} if macro_keys else {}
    return {"overall": aggregate([r["m"] for r in rows]), "macro_over_buckets": macro, "buckets": buckets,
            "slices": {s: aggregate(v) for s, v in sorted(by_slice.items())}}


async def run_mode(rt, examples, mode, k):
    rows = []
    t0 = time.perf_counter()
    for e in examples:
        ranked = await rt.retriever.rank(e["query"], mode, k)
        rows.append({"query_id": e["query_id"], "bucket": e["bucket"], "tags": e["tags"],
                     "m": query_metrics(ranked, set(e["positive_chunk_ids"])), "top5": ranked[:5]})
    return rows, (time.perf_counter() - t0) * 1000 / max(1, len(examples))


async def run_interactive(rt, convs, k):
    from hams_rag.generation.citations import strip_markers
    from hams_rag.interactive.rewrite import needs_rewrite

    out = {"raw": [], "rewriter": [], "gold": []}
    rewriter = rt.interactive.rewriter
    for c in convs:
        history = []
        prev_rw = None
        for i, t in enumerate(c["turns"], start=1):
            rel = set(t["gold_chunk_ids"])
            rw = t["query"]
            if needs_rewrite(t["query"], i):
                rw = await rewriter.rewrite(history[-3:], t["query"], prev_rw)
            for variant, q in (("raw", t["query"]), ("rewriter", rw), ("gold", t["gold_rewrite"])):
                ranked = await rt.retriever.rank(q, "hybrid_rerank", k)
                out[variant].append({"query_id": f"{c['conversation_id']}#{i}", "bucket": t["language"],
                                     "tags": ["followup"] if i > 1 else [], "m": query_metrics(ranked, rel),
                                     "turn": i, "query": t["query"], "rewritten": rw, "gold_rewrite": t["gold_rewrite"]})
            history.append((t["query"], strip_markers(t["reference_answer"])))
            prev_rw = rw
    return out


def miracl_ood(rt, path: Path) -> dict:
    import numpy as np

    rows = read_jsonl(path)
    if not rows or rt.embedder is None:
        return {}
    per = []
    for r in rows:
        docs = r["positives"] + r["negatives"]
        vecs = rt.embedder.embed([r["query"]] + docs)
        scores = vecs[1:] @ vecs[0]
        ranked = [str(i) for i in np.argsort(-scores)]
        per.append(query_metrics(ranked, {str(i) for i in range(len(r["positives"]))}))
    return aggregate(per)


def to_markdown(report: dict) -> str:
    lines = [f"# Retrieval report — profile `{report['profile']}`", "",
             f"Test queries: {report['n_queries']}. Models: {json.dumps(report['models'])}", "",
             "| Mode | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR@10 | nDCG@10 | Hit@5 | ms/query |",
             "|---|---|---|---|---|---|---|---|---|"]
    for mode, r in report["modes"].items():
        o = r["overall"]
        lines.append(f"| {mode} | {o['recall@1']} | {o['recall@5']} | {o['recall@10']} | {o['recall@20']} | "
                     f"{o['mrr@10']} | {o['ndcg@10']} | {o['hit@5']} | {r['ms_per_query']:.1f} |")
    for mode, r in report["modes"].items():
        lines += ["", f"## {mode}: per bucket", "", "| Bucket | n | Recall@5 | MRR@10 | nDCG@10 (95% CI) |", "|---|---|---|---|---|"]
        for b, m in r["buckets"].items():
            lines.append(f"| {b} | {m['n']} | {m['recall@5']} | {m['mrr@10']} | {m['ndcg@10']} {m.get('ndcg@10_ci95', '')} |")
        if r["slices"]:
            lines += ["", "| Slice | n | Recall@5 | nDCG@10 |", "|---|---|---|---|"]
            for s, m in r["slices"].items():
                lines.append(f"| {s} | {m['n']} | {m['recall@5']} | {m['ndcg@10']} |")
    if report.get("interactive"):
        lines += ["", "## Interactive (conversation test turns, hybrid_rerank)", "",
                  "| Variant | n | Recall@5 | MRR@10 | nDCG@10 |", "|---|---|---|---|---|"]
        for v, r in report["interactive"].items():
            o = r["overall"]
            lines.append(f"| {v} | {o['n']} | {o['recall@5']} | {o['mrr@10']} | {o['ndcg@10']} |")
    if report.get("miracl_ar_dev"):
        m = report["miracl_ar_dev"]
        lines += ["", f"Out-of-domain MIRACL-ar dev (dense, rerank-style): nDCG@10 {m['ndcg@10']}, Recall@5 {m['recall@5']}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--modes", nargs="*", default=MODES)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--no-interactive", action="store_true")
    ap.add_argument("--miracl", default="data/public/miracl_ar_dev.jsonl")
    ap.add_argument("--data-dir", default="data")
    args = ap.parse_args()

    settings = load_settings(profile=args.profile)
    rt = Runtime(settings)
    examples = [e for e in read_jsonl(ROOT / args.data_dir / f"{args.split}.jsonl") if not e.get("aug_type")]
    known = {c.chunk_id for c in rt.kb.store.iter_chunks()}
    missing = {p for e in examples for p in e["positive_chunk_ids"]} - known
    if missing:
        raise SystemExit(f"{len(missing)} gold chunk ids are not in the served index (e.g. {sorted(missing)[:3]}). "
                         "Run build_index.py on the same corpus/chunking as prepare_data.py.")
    report = {"profile": settings.profile, "split": args.split, "n_queries": len(examples),
              "models": {"embedder": rt.embedder.model_id if rt.embedder else None,
                         "reranker": rt.reranker.model_id}, "modes": {}, "per_query": {}}
    for mode in args.modes:
        rows, ms = asyncio.run(run_mode(rt, examples, mode, args.k))
        report["modes"][mode] = {**group_report(rows), "ms_per_query": round(ms, 2)}
        report["per_query"][mode] = {r["query_id"]: r["m"] for r in rows}
        o = report["modes"][mode]["overall"]
        print(f"{mode:<14} R@5={o['recall@5']:.3f} MRR={o['mrr@10']:.3f} nDCG@10={o['ndcg@10']:.3f} ({ms:.1f} ms/q)")
    convs = read_jsonl(ROOT / args.data_dir / f"conversations_{args.split}.jsonl")
    if convs and not args.no_interactive:
        inter = asyncio.run(run_interactive(rt, convs, args.k))
        report["interactive"] = {v: group_report(rows) for v, rows in inter.items()}
        report["interactive_turns"] = inter["rewriter"]
    if (ROOT / args.miracl).exists():
        report["miracl_ar_dev"] = miracl_ood(rt, ROOT / args.miracl)
    out_dir = settings.paths.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"retrieval_{settings.profile}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                                                encoding="utf-8")
    (out_dir / f"retrieval_report_{settings.profile}.md").write_text(to_markdown(report), encoding="utf-8")
    print(f"written {out_dir / f'retrieval_report_{settings.profile}.md'}")


if __name__ == "__main__":
    main()
