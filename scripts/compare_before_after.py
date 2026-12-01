#!/usr/bin/env python
"""Generate THE before-vs-after fine-tuning table from benchmark outputs (never edit it by hand).

    python scripts/compare_before_after.py --before base --after finetuned

Inputs (results/): retrieval_<profile>.json, generation_<profile>.json, latency_<profile>.json
(optional: run benchmark_latency.py with --out results/latency_<profile>.json per profile),
concurrency_<profile>.json, human_eval.json (optional).
Retrieval rows get paired bootstrap Δ, 95% CI and p-values on per-query metrics.
Writes results/before_finetuning_metrics.json, after_finetuning_metrics.json, before_after.md.
"""
import argparse
import json
from pathlib import Path

import _bootstrap

from hams_rag.config import load_settings
from hams_rag.eval.metrics import paired_bootstrap


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def bucket_metric(ret, mode, bucket, metric):
    try:
        return ret["modes"][mode]["buckets"][bucket][metric]
    except (KeyError, TypeError):
        return None


def per_query_bucket(ret, mode, bucket, metric, test_rows):
    if not ret:
        return {}
    ids = {r["query_id"] for r in test_rows if r["bucket"] == bucket or
           (bucket == "cross_lingual" and r["bucket"] in ("xl_ar2en", "xl_en2ar"))}
    return {q: m[metric] for q, m in ret.get("per_query", {}).get(mode, {}).items() if q in ids}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--before", default="base")
    ap.add_argument("--after", default="finetuned")
    ap.add_argument("--mode", default="hybrid_rerank", help="retrieval config used for Smart AI Search")
    args = ap.parse_args()
    res = load_settings().paths.results_dir
    root = Path(_bootstrap.ROOT)
    test_rows = [json.loads(l) for l in (root / "data" / "test.jsonl").read_text(encoding="utf-8").split("\n") if l.strip()]
    rb, ra = load(res / f"retrieval_{args.before}.json"), load(res / f"retrieval_{args.after}.json")
    gb, ga = load(res / f"generation_{args.before}.json"), load(res / f"generation_{args.after}.json")
    lb, la = load(res / f"latency_{args.before}.json"), load(res / f"latency_{args.after}.json")
    human = load(res / "human_eval.json") or {}
    cb = load(res / f"concurrency_{args.before}.json") or {}
    ca = load(res / f"concurrency_{args.after}.json") or {}

    rows = []

    def add(name, b, a, stats=None, lower_is_better=False):
        delta = (a - b) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None
        rows.append({"metric": name, "before": b, "after": a, "delta": round(delta, 4) if delta is not None else None,
                     "ci95": stats["ci"] if stats else None, "p_value": stats["p_value"] if stats else None,
                     "lower_is_better": lower_is_better})

    for metric, label in (("recall@5", "Recall@5"), ("mrr@10", "MRR"), ("ndcg@10", "nDCG@10")):
        for bucket, bl in (("ar", "AR"), ("en", "EN"), ("cross_lingual", "cross-lingual"), ("mixed", "mixed"),
                           ("dialect", "dialect")):
            if metric != "recall@5" and bucket in ("mixed", "dialect", "cross_lingual") and label != "nDCG@10":
                continue
            b = bucket_metric(rb, args.mode, bucket, metric)
            a = bucket_metric(ra, args.mode, bucket, metric)
            qb = per_query_bucket(rb, args.mode, bucket, metric, test_rows)
            qa = per_query_bucket(ra, args.mode, bucket, metric, test_rows)
            common = sorted(set(qb) & set(qa))
            stats = paired_bootstrap([qb[q] for q in common], [qa[q] for q in common]) if common else None
            if stats:
                stats = {"ci": [round(x, 4) for x in stats["ci"]], "p_value": round(stats["p_value"], 4)}
            add(f"{label} ({bl})", b, a, stats)

    def gen(g, key, mode="smart_ai_search"):
        try:
            v = g[mode]["overall"][key]
            return v
        except (KeyError, TypeError):
            return None

    add("Faithfulness", gen(gb, "faithfulness"), gen(ga, "faithfulness"))
    add("Answer relevance", gen(gb, "answer_relevance"), gen(ga, "answer_relevance"))
    add("Hallucination rate (answerable)", gen(gb, "hallucination_rate_answerable"),
        gen(ga, "hallucination_rate_answerable"), lower_is_better=True)
    add("Hallucination rate (unanswerable answered)", gen(gb, "hallucination_rate_unanswerable"),
        gen(ga, "hallucination_rate_unanswerable"), lower_is_better=True)
    nfb, nfa = gen(gb, "not_found"), gen(ga, "not_found")
    add("Not-found F1", (nfb or {}).get("f1"), (nfa or {}).get("f1"))
    add("Citation precision", gen(gb, "citation_precision"), gen(ga, "citation_precision"))
    add("Citation recall", gen(gb, "citation_recall"), gen(ga, "citation_recall"))
    add("Language correctness", gen(gb, "language_correct"), gen(ga, "language_correct"))
    for key, label in (("meaning", "Rater evaluation: meaning (1-5)"), ("faithfulness", "Rater evaluation: faithfulness (1-5)"),
                       ("completeness", "Rater evaluation: completeness (1-5)"),
                       ("citation_quality", "Rater evaluation: citation quality (1-5)"),
                       ("fluency_ar", "Rater evaluation: fluency AR (1-5)"), ("fluency_en", "Rater evaluation: fluency EN (1-5)")):
        add(label, human.get(args.before, {}).get(key), human.get(args.after, {}).get(key))

    def lat(l, mode, stage, stat):
        try:
            return l[f"{mode}@http"]["server_stages_ms"][stage][stat] if f"{mode}@http" in l else \
                l[f"{mode}@inprocess"]["answered"]["stages_ms"][stage][stat]
        except (KeyError, TypeError):
            return None

    add("Time to first token p50 (ms)", lat(lb, "smart_ai_search", "time_to_first_token", "p50"),
        lat(la, "smart_ai_search", "time_to_first_token", "p50"), lower_is_better=True)
    add("Total latency Smart AI, mean (ms)", lat(lb, "smart_ai_search", "total", "avg"),
        lat(la, "smart_ai_search", "total", "avg"), lower_is_better=True)
    add("p95 latency Smart AI (ms)", lat(lb, "smart_ai_search", "total", "p95"),
        lat(la, "smart_ai_search", "total", "p95"), lower_is_better=True)
    add("Quick Search p95 (ms)", lat(lb, "quick_search", "total", "p95"), lat(la, "quick_search", "total", "p95"),
        lower_is_better=True)
    def level(c, mode, users, field):
        r = next((x for x in c.get("levels", []) if x["mode"] == mode and x["users"] == users), None)
        if r is None:
            return None
        return r["throughput_qps"] if field == "qps" else r["latency_ms"].get(field)

    def peak(c):
        return max((r["gpu_memory"].get("peak_gb", 0) for r in c.get("levels", []) if r["gpu_memory"].get("available")),
                   default=None)

    add("Smart AI p95, 1 user over HTTP (ms)", level(cb, "smart_ai_search", 1, "p95"),
        level(ca, "smart_ai_search", 1, "p95"), lower_is_better=True)
    add("Smart AI throughput, 16 users (queries/s)", level(cb, "smart_ai_search", 16, "qps"),
        level(ca, "smart_ai_search", 16, "qps"))
    add("GPU memory peak, both GPUs (GB)", peak(cb), peak(ca), lower_is_better=True)

    def host(c):
        return max((r.get("host_memory", {}).get("system_used_gb", 0) for r in c.get("levels", [])), default=None)

    add("CPU memory: host RAM used, peak, whole VM (GB)", host(cb), host(ca), lower_is_better=True)

    (res / "before_finetuning_metrics.json").write_text(json.dumps({r["metric"]: r["before"] for r in rows},
                                                                  ensure_ascii=False, indent=2), encoding="utf-8")
    (res / "after_finetuning_metrics.json").write_text(json.dumps({r["metric"]: r["after"] for r in rows},
                                                                 ensure_ascii=False, indent=2), encoding="utf-8")
    md = ["# Before vs after fine-tuning", "",
          f"Profiles: before=`{args.before}`, after=`{args.after}`; retrieval config `{args.mode}`. "
          "Δ = after − before; CI and p from a paired bootstrap over the same test queries.", "",
          "| Metric | Before | After | Δ | 95% CI of Δ | p |", "|---|---|---|---|---|---|"]
    fmt = lambda v: "—" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))
    for r in rows:
        md.append(f"| {r['metric']} | {fmt(r['before'])} | {fmt(r['after'])} | {fmt(r['delta'])} | "
                  f"{r['ci95'] or '—'} | {fmt(r['p_value'])} |")
    out = res / "before_after.md"
    old = out.read_text(encoding="utf-8") if out.exists() else ""
    if "\n## Conclusion" in old:
        md += ["", "## Conclusion" + old.split("\n## Conclusion", 1)[1].rstrip("\n")]
    else:
        md += ["", "Write the conclusion below the table under a `## Conclusion` heading (kept when this file is "
               "regenerated): did fine-tuning improve retrieval (where most?), answer quality (through which "
               "component), latency? Cite the numbers."]
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
