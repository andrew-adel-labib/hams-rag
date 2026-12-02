#!/usr/bin/env python
"""Write the before/after reports under the file names the assessment lists.

    python scripts/combine_reports.py --before base --after finetuned

Reads results/{retrieval,generation,latency,concurrency}_<profile>.json and the matching per-profile .md
files, and writes results/retrieval_report.md, generation_report.md, latency_report.md and
concurrency_report.md (+ concurrency_report.json): a side-by-side summary first, then both full
per-profile reports. Nothing is measured here; every number is copied from those files.
"""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MODE_OF_CONFIG = {"bm25": "Quick Search", "dense": "dense only (ablation)", "hybrid": "hybrid, no rerank (ablation)",
                  "hybrid_rerank": "Smart AI / Interactive"}


def load(name: str) -> dict:
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def fmt(v, nd: int = 4) -> str:
    if isinstance(v, (int, float)):
        return f"{v:.{nd}f}".rstrip("0").rstrip(".") if isinstance(v, float) else str(v)
    return "-" if v is None else str(v)


def delta(a, b) -> str:
    return f"{b - a:+.4f}" if isinstance(a, (int, float)) and isinstance(b, (int, float)) else "-"


def embed(md_name: str, title: str) -> list[str]:
    """A per-profile report, its headings pushed one level down, under a section title."""
    p = RES / md_name
    if not p.exists():
        return [f"## {title}", "", f"_{md_name} not found._", ""]
    body = p.read_text(encoding="utf-8").split("\n")
    if body and body[0].startswith("# "):
        body = body[1:]
    return [f"## {title}", "", f"Source: `results/{md_name}`.", ""] + [
        re.sub(r"^(#+) ", lambda m: "#" + m.group(1) + " ", line) for line in body] + [""]


def header(title: str, before: str, after: str, extra: str) -> list[str]:
    return [f"# {title}", "", f"Before fine-tuning = profile `{before}`; after = profile `{after}`. Same hardware, "
            "code, settings and test split (README sections 7.1 and 12). " + extra, ""]


def retrieval(before: str, after: str) -> str:
    b, a = load(f"retrieval_{before}.json"), load(f"retrieval_{after}.json")
    out = header("Retrieval report", before, after,
                 f"Held-out test split: {a.get('n_queries', b.get('n_queries'))} queries, never used in training.")
    out += ["Search mode ↔ retrieval configuration: Quick Search = `bm25`; Smart AI and Interactive = "
            "`hybrid_rerank` (Interactive on the rewritten follow-up, see below). `dense` and `hybrid` are the "
            "ablations the brief asks for.", "",
            "## All configurations, overall", "",
            "| Config | Used by | Profile | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR@10 | nDCG@10 | Hit@5 |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for cfg in ("bm25", "dense", "hybrid", "hybrid_rerank"):
        for prof, r in ((before, b), (after, a)):
            o = r.get("modes", {}).get(cfg, {}).get("overall", {})
            out.append(f"| {cfg} | {MODE_OF_CONFIG[cfg]} | {prof} | " + " | ".join(
                fmt(o.get(k)) for k in ("recall@1", "recall@5", "recall@10", "recall@20", "mrr@10", "ndcg@10",
                                        "hit@5")) + " |")
    for cfg in ("bm25", "hybrid_rerank"):
        out += ["", f"## {cfg} ({MODE_OF_CONFIG[cfg]}) per language bucket", "",
                "| Bucket | n | Recall@5 before | after | MRR@10 before | after | nDCG@10 before | after | Δ nDCG@10 |",
                "|---|---|---|---|---|---|---|---|---|"]
        bb = b.get("modes", {}).get(cfg, {}).get("buckets", {})
        ab = a.get("modes", {}).get(cfg, {}).get("buckets", {})
        for k in sorted(set(bb) | set(ab)):
            x, y = bb.get(k, {}), ab.get(k, {})
            out.append(f"| {k} | {y.get('n', x.get('n'))} | {fmt(x.get('recall@5'))} | {fmt(y.get('recall@5'))} | "
                       f"{fmt(x.get('mrr@10'))} | {fmt(y.get('mrr@10'))} | {fmt(x.get('ndcg@10'))} | "
                       f"{fmt(y.get('ndcg@10'))} | {delta(x.get('ndcg@10'), y.get('ndcg@10'))} |")
    out += ["", "## Interactive (conversation test turns, hybrid_rerank)", "",
            "| Query used for retrieval | Profile | n | Recall@5 | MRR@10 | nDCG@10 |", "|---|---|---|---|---|---|"]
    for var in ("raw", "rewriter", "gold"):
        for prof, r in ((before, b), (after, a)):
            o = r.get("interactive", {}).get(var, {}).get("overall", {})
            out.append(f"| {var} | {prof} | {fmt(o.get('n'))} | {fmt(o.get('recall@5'))} | {fmt(o.get('mrr@10'))} | "
                       f"{fmt(o.get('ndcg@10'))} |")
    mb, ma = b.get("miracl_ar_dev", {}), a.get("miracl_ar_dev", {})
    if mb or ma:
        out += ["", "## Out of domain: MIRACL-ar dev (forgetting check)", "",
                f"nDCG@10 {fmt(mb.get('ndcg@10'))} → {fmt(ma.get('ndcg@10'))}; "
                f"Recall@5 {fmt(mb.get('recall@5'))} → {fmt(ma.get('recall@5'))} (n = {ma.get('n', mb.get('n'))})."]
    out += ["", "Paired-bootstrap confidence intervals for the before/after deltas: `results/before_after.md`.", ""]
    out += embed(f"retrieval_report_{before}.md", f"Full report: before ({before})")
    out += embed(f"retrieval_report_{after}.md", f"Full report: after ({after})")
    return "\n".join(out)


GEN_KEYS = ["n", "faithfulness", "answer_relevance", "context_precision", "context_recall", "citation_precision",
            "citation_recall", "citation_validity", "hallucination_rate_answerable", "hallucination_rate_unanswerable",
            "number_accuracy", "language_correct", "untranslated", "bleu", "chrf", "rouge_l"]


def generation(before: str, after: str) -> str:
    b, a = load(f"generation_{before}.json"), load(f"generation_{after}.json")
    out = header("Generation report", before, after, f"Judge: {a.get('judge') or b.get('judge')} (the same for "
                 "both profiles). Answers are generated on the held-out QA test split.")
    for mode in ("smart_ai_search", "interactive"):
        x, y = b.get(mode, {}).get("overall", {}), a.get(mode, {}).get("overall", {})
        out += [f"## {mode}", "", "| Metric | Before | After | Δ |", "|---|---|---|---|"]
        for k in GEN_KEYS:
            if k in x or k in y:
                out.append(f"| {k} | {fmt(x.get(k))} | {fmt(y.get(k))} | "
                           f"{'-' if k == 'n' else delta(x.get(k), y.get(k))} |")
        nx, ny = x.get("not_found", {}), y.get("not_found", {})
        for k in ("precision", "recall", "f1", "false_abstain_rate"):
            if k in nx or k in ny:
                out.append(f"| not_found {k} | {fmt(nx.get(k))} | {fmt(ny.get(k))} | {delta(nx.get(k), ny.get(k))} |")
        out.append("")
    rx, ry = b.get("interactive_rewrite", {}), a.get("interactive_rewrite", {})
    if rx or ry:
        out += ["## Query rewriting (Interactive)", "", "| Metric | Before | After |", "|---|---|---|"]
        for k in sorted(set(rx) | set(ry)):
            out.append(f"| {k} | {fmt(rx.get(k))} | {fmt(ry.get(k))} |")
        out.append("")
    out += embed(f"generation_report_{before}.md", f"Full report: before ({before})")
    out += embed(f"generation_report_{after}.md", f"Full report: after ({after})")
    return "\n".join(out)


def latency(before: str, after: str) -> str:
    b, a = load(f"latency_{before}.json"), load(f"latency_{after}.json")
    out = header("Latency report", before, after, "Full pipeline per request: preprocessing, retrieval, rerank, "
                 "prompt construction, generation, citation extraction and serialization; HTTP rows also include "
                 "the network round trip and SSE streaming. Answer and rewrite caches bypassed.")
    out += ["## p95 summary (ms)", "", "| Measurement | Before | After | Target (L4) |", "|---|---|---|---|"]

    def p95(r, sec, stage=None, client=False):
        d = r.get(sec, {})
        if client:
            return d.get("client_total_ms" if stage is None else "client_ttft_ms", {}).get("p95")
        st = d.get("stages_ms") or d.get("answered", {}).get("stages_ms") or d.get("server_stages_ms") or {}
        return st.get(stage, {}).get("p95")

    rows = [("Quick Search total, in process", "quick_search@inprocess", "total", False, "< 100"),
            ("Quick Search, HTTP client", "quick_search@http", None, True, "< 100"),
            ("Smart AI first retrieved result, in process", "smart_ai_search@inprocess", "time_to_first_result", False, ""),
            ("Smart AI TTFT, HTTP client", "smart_ai_search@http", "ttft", True, "< 1500"),
            ("Smart AI total, HTTP client", "smart_ai_search@http", None, True, "< 4000"),
            ("Interactive query rewrite, in process", "interactive@inprocess", "query_rewrite", False, "< 200"),
            ("Interactive TTFT, HTTP client", "interactive@http", "ttft", True, "< 1500"),
            ("Interactive total, HTTP client", "interactive@http", None, True, "< 4000")]
    for label, sec, stage, client, tgt in rows:
        st = None if stage in (None, "ttft") else stage
        if client:
            vb = (b.get(sec, {}).get("client_ttft_ms" if stage == "ttft" else "client_total_ms", {})).get("p95")
            va = (a.get(sec, {}).get("client_ttft_ms" if stage == "ttft" else "client_total_ms", {})).get("p95")
        else:
            vb, va = p95(b, sec, st), p95(a, sec, st)
        out.append(f"| {label} | {fmt(vb, 1)} | {fmt(va, 1)} | {tgt} |")
    out += ["", "Hardware: 2× NVIDIA T4 16 GB on Kaggle (README section 7.1), not the L4 the targets refer to.", ""]
    out += embed(f"latency_{before}.md", f"Full report: before ({before})")
    out += embed(f"latency_{after}.md", f"Full report: after ({after})")
    return "\n".join(out)


def concurrency(before: str, after: str) -> tuple[str, dict]:
    b, a = load(f"concurrency_{before}.json"), load(f"concurrency_{after}.json")
    out = header("Concurrency report", before, after, f"{a.get('duration_s', b.get('duration_s'))} s per level and "
                 "mode, closed-loop users, answer cache bypassed (`no_cache`).")
    out += ["## Summary per mode and level", "",
            "| Mode | Users | QPS before | after | avg ms before | after | p95 ms before | after | failures before | after |"
            " GPU peak GB before | after | host RAM used GB before | after |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    lb = {(x["mode"], x["users"]): x for x in b.get("levels", [])}
    la = {(x["mode"], x["users"]): x for x in a.get("levels", [])}
    for key in sorted(set(lb) | set(la), key=lambda k: (["quick_search", "smart_ai_search", "interactive",
                                                         "mixed"].index(k[0]) if k[0] in
                                                        ("quick_search", "smart_ai_search", "interactive", "mixed")
                                                        else 9, k[1])):
        x, y = lb.get(key, {}), la.get(key, {})
        cells = []
        for f, nd in ((lambda r: r.get("throughput_qps"), 2), (lambda r: r.get("latency_ms", {}).get("avg"), 1),
                      (lambda r: r.get("latency_ms", {}).get("p95"), 1), (lambda r: r.get("failure_rate"), 3),
                      (lambda r: r.get("gpu_memory", {}).get("peak_gb"), 1),
                      (lambda r: r.get("host_memory", {}).get("system_used_gb"), 1)):
            cells += [fmt(f(x), nd) if x else "-", fmt(f(y), nd) if y else "-"]
        out.append(f"| {key[0]} | {key[1]} | " + " | ".join(cells) + " |")
    out += ["", f"Knee (highest users with Smart AI p95 < {a.get('slo_ms', 4000)} ms): before {b.get('knee')}, "
            f"after {a.get('knee')}.", "",
            "GPU memory is what the processes reserve on both T4s together, not what they need: vLLM pre-allocates "
            "a fixed share of each GPU for its KV cache (README section 13). Host RAM is the whole VM, including the vLLM "
            "processes.", ""]
    out += embed(f"concurrency_{before}.md", f"Full report: before ({before})")
    out += embed(f"concurrency_{after}.md", f"Full report: after ({after})")
    return "\n".join(out), {"before": before, "after": after, before: b, after: a}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--before", default="base")
    ap.add_argument("--after", default="finetuned")
    args = ap.parse_args()
    for name, text in (("retrieval_report.md", retrieval(args.before, args.after)),
                       ("generation_report.md", generation(args.before, args.after)),
                       ("latency_report.md", latency(args.before, args.after))):
        (RES / name).write_text(text, encoding="utf-8")
        print(f"wrote results/{name}")
    md, js = concurrency(args.before, args.after)
    (RES / "concurrency_report.md").write_text(md, encoding="utf-8")
    (RES / "concurrency_report.json").write_text(json.dumps(js, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote results/concurrency_report.md, results/concurrency_report.json")


if __name__ == "__main__":
    main()
