#!/usr/bin/env python
"""Ablation: which fine-tuned component helps the answers? Three profiles on the same test questions.

    python scripts/ablation_report.py

    base          off-the-shelf embedder, reranker, rewriter and generator
    finetuned     all four fine-tuned
    ft_retrieval  fine-tuned embedder, reranker and rewriter + the BASE generator (no generator LoRA)

ft_retrieval vs base isolates the effect of fine-tuned retrieval on answers; finetuned vs ft_retrieval
isolates the generator LoRA. Reads results/generation_outputs_<profile>.jsonl (judged, per question) and
writes results/ablation.md and results/ablation_metrics.json. Paired bootstrap over the same questions;
a "## Conclusion" section already in ablation.md is kept when the file is regenerated.
"""
import json
import sys
from pathlib import Path

import _bootstrap

from hams_rag.eval.generation import summarize
from hams_rag.eval.metrics import mean, paired_bootstrap

ROOT = Path(_bootstrap.ROOT)
RES = ROOT / "results"
PROFILES = ("base", "finetuned", "ft_retrieval")
LABEL = {"base": "base", "finetuned": "fine-tuned (all)", "ft_retrieval": "fine-tuned retrieval + base generator"}
PAIRED = [("faithfulness", "Faithfulness"), ("answer_relevance", "Answer relevance"),
          ("citation_precision", "Citation precision"), ("citation_recall", "Citation recall"),
          ("chrf_sent", "chrF (sentence)"), ("language_correct", "Language correctness")]


def load(profile: str) -> dict:
    p = RES / f"generation_outputs_{profile}.jsonl"
    if not p.exists():
        sys.exit(f"{p.relative_to(ROOT)} missing: run bench-generation and judge for --profile {profile}")
    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").split("\n") if line.strip()]
    return {(r["mode"], r["id"]): r for r in rows}


def per_item(r: dict, key: str) -> float | None:
    s = r["s"]
    if key == "false_abstain":
        return float(s["not_found"]) if s["answerable"] else None
    return float(s[key]) if key in s and s[key] is not None else None


def paired(a: dict, b: dict, ids: list, key: str) -> dict | None:
    pairs = [(per_item(a[i], key), per_item(b[i], key)) for i in ids]
    pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
    if not pairs:
        return None
    res = paired_bootstrap([x for x, _ in pairs], [y for _, y in pairs])
    return {"n": len(pairs), "delta": round(res["delta"], 4), "ci95": [round(c, 4) for c in res["ci"]],
            "p": round(res["p_value"], 4)}


def pct(xs: list[float], q: float) -> float:
    return round(xs[min(len(xs) - 1, int(q * len(xs)))], 1)


def fmt(v) -> str:
    return "—" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))


def cell(d: dict | None) -> str:
    return "—" if not d else f"{d['delta']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}], p {d['p']:.4f}"


def main() -> None:
    data = {p: load(p) for p in PROFILES}
    out = {"profiles": LABEL, "modes": {}}
    md = ["# Ablation: fine-tuned retrieval with the base generator", "",
          "Same test questions, same hardware and settings, same judge for all three profiles. Profiles:", ""]
    md += [f"- `{p}`: {LABEL[p]}" for p in PROFILES]
    md += ["", "Δ columns: paired bootstrap over the same questions (2,000 resamples), 95% CI and two-sided p.",
           "`ft_retrieval − base` = effect of fine-tuned retrieval on the answers; "
           "`finetuned − ft_retrieval` = effect of the generator LoRA.", ""]
    for mode in ("smart_ai_search", "interactive"):
        ids = sorted(set.intersection(*[{k for k in d if k[0] == mode} for d in data.values()]))
        if not ids:
            continue
        summ = {p: summarize([data[p][i] for i in ids]) for p in PROFILES}
        m = {"n": len(ids), "summary": summ, "paired": {}}
        md += [f"## {mode} ({len(ids)} questions)", "",
               "| Metric | base | finetuned | ft_retrieval | Δ ft_retrieval − base | Δ finetuned − ft_retrieval |",
               "|---|---|---|---|---|---|"]
        for key, label in PAIRED + [("false_abstain", "False-abstain rate (answerable)")]:
            vals = []
            for p in PROFILES:
                xs = [per_item(data[p][i], key) for i in ids]
                xs = [x for x in xs if x is not None]
                vals.append(round(mean(xs), 4) if xs else None)
            d1 = paired(data["base"], data["ft_retrieval"], ids, key)
            d2 = paired(data["ft_retrieval"], data["finetuned"], ids, key)
            m["paired"][key] = {"means": dict(zip(PROFILES, vals)), "ft_retrieval_minus_base": d1,
                                "finetuned_minus_ft_retrieval": d2}
            md.append(f"| {label} | " + " | ".join(fmt(v) for v in vals) + f" | {cell(d1)} | {cell(d2)} |")
        for key, label in (("hallucination_rate_answerable", "Hallucination rate (answered, answerable)"),
                           ("hallucination_rate_unanswerable", "Unanswerable questions answered")):
            md.append(f"| {label} | " + " | ".join(fmt(summ[p].get(key)) for p in PROFILES) + " | — | — |")
        md.append("| Not-found F1 | " + " | ".join(fmt(summ[p]["not_found"]["f1"]) for p in PROFILES) + " | — | — |")
        md.append("| BLEU / chrF (corpus) | " + " | ".join(
            f"{summ[p].get('bleu', '—')} / {summ[p].get('chrf', '—')}" for p in PROFILES) + " | — | — |")
        md.append("")
        out["modes"][mode] = m

    md += ["## Latency while generating the test answers (in process, one request at a time, ms)", "",
           "| Mode | Profile | n | total p50 | total p95 | TTFT p50 |", "|---|---|---|---|---|---|"]
    lat = {}
    for mode in ("smart_ai_search", "interactive"):
        for p in PROFILES:
            rows = [r for k, r in data[p].items() if k[0] == mode]
            tot = sorted(r["latency_ms"]["total"] for r in rows if r.get("latency_ms", {}).get("total") is not None)
            ttft = sorted(r["latency_ms"]["time_to_first_token"] for r in rows
                          if r.get("latency_ms", {}).get("time_to_first_token") is not None)
            if not tot:
                continue
            q = {"n": len(tot), "total_p50": pct(tot, 0.5), "total_p95": pct(tot, 0.95),
                 "ttft_p50": pct(ttft, 0.5) if ttft else None}
            lat.setdefault(mode, {})[p] = q
            ms = lambda v: "—" if v is None else f"{v:,.0f}"
            md.append(f"| {mode} | {p} | {q['n']} | {ms(q['total_p50'])} | {ms(q['total_p95'])} | "
                      f"{ms(q['ttft_p50'])} |")
    out["latency"] = lat
    md += ["", "These are the answers' own timings, so the three profiles are measured identically; the HTTP and "
           "concurrency figures for `base` and `finetuned` are in `latency_report.md` and `concurrency_report.md`.", ""]

    ret = {p: json.loads((RES / f"retrieval_{p}.json").read_text(encoding="utf-8"))
           for p in PROFILES if (RES / f"retrieval_{p}.json").exists()}
    if ret:
        md += ["## Retrieval (hybrid + rerank, test split)", "",
               "| Profile | Recall@5 | nDCG@10 | Interactive nDCG@10 (rewriter) |", "|---|---|---|---|"]
        for p, r in ret.items():
            o = r.get("modes", {}).get("hybrid_rerank", {}).get("overall", {})
            it = r.get("interactive", {}).get("rewriter", {}).get("overall", {})
            md.append(f"| {p} | {fmt(o.get('recall@5'))} | {fmt(o.get('ndcg@10'))} | {fmt(it.get('ndcg@10'))} |")
        md += ["", "`ft_retrieval` uses the same embedder, reranker and rewriter as `finetuned`, so its retrieval "
               "rows should match `finetuned`; a difference would point to non-determinism in indexing.", ""]

    path = RES / "ablation.md"
    old = path.read_text(encoding="utf-8") if path.exists() else ""
    if "\n## Conclusion" in old:
        md += ["## Conclusion" + old.split("\n## Conclusion", 1)[1].rstrip("\n")]
    path.write_text("\n".join(md) + "\n", encoding="utf-8")
    (RES / "ablation_metrics.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
