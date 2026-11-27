"""Generation scoring shared by the live benchmark and the offline judge.

``scripts/benchmark_generation.py`` runs the system and scores every answer; ``scripts/judge_outputs.py``
re-scores the saved answers later with an LLM judge. Both call the functions below, so a metric has one
definition whichever script produced it.

Two-pass judging (one L4): the 24B judge cannot share the GPU with the serving stack, so the benchmark
runs with ``--judge none`` (deterministic metrics only) while the stack is up, and the judge metrics are
added afterwards from ``results/generation_outputs_<profile>.jsonl``.
"""
from __future__ import annotations

import json
from collections import defaultdict

from ..generation.citations import parse_citations, strip_markers
from ..generation.grounding import answer_language, unsupported_numbers, untranslated_terms
from .judge import citation_scores, context_precision
from .metrics import bootstrap_ci, mean
from .text_metrics import corpus_bleu_chrf, rouge_l_f, sentence_chrf

# Metrics that need a judge (LLM or heuristic). Everything else is deterministic.
JUDGE_KEYS = ("faithfulness", "answer_relevance", "context_precision", "context_recall",
              "citation_recall", "citation_precision", "rewrite_equivalent")


def cited_texts(citations: list[dict], contexts: list[dict]) -> dict[int, str]:
    """Citation marker id -> full text of the cited chunk (falls back to the snippet)."""
    return {c["id"]: next((x["text"] for x in contexts if x["chunk_id"] == c["chunk_id"]), c["snippet"])
            for c in citations}


def deterministic_scores(answer: str, not_found: bool, answerable: bool, expected_lang: str,
                         citations: list[dict], contexts: list[dict], grounding: dict) -> dict:
    """Scores that need no judge: language, untranslated terms, citation validity, numbers, overlap."""
    ctx = [c["text"] for c in contexts]
    s = {"not_found": not_found, "answerable": answerable}
    lang, _ = answer_language(answer, ctx)
    s["language_correct"] = float(lang in (expected_lang, "unknown"))
    s["untranslated"] = float(bool(untranslated_terms(answer, expected_lang, ctx)))
    if not_found:
        return s
    s["citation_validity"] = float(bool(citations) and not grounding.get("invalid_citations"))
    s["number_accuracy"] = float(not unsupported_numbers(answer, list(cited_texts(citations, contexts).values())))
    return s


def overlap_scores(answer: str, reference: str) -> dict:
    return {"rouge_l": rouge_l_f(answer, reference), "chrf_sent": sentence_chrf(answer, reference)}


def judge_scores(judge, question: str, answer: str, reference: str, answerable: bool,
                 citations: list[dict], contexts: list[dict]) -> dict:
    """RAGAS / ALCE metrics for one answered (not NOT_FOUND) question."""
    ctx_text = "\n".join(c["text"] for c in contexts)
    cited = cited_texts(citations, contexts)
    clean = strip_markers(answer)
    s = {"faithfulness": judge.faithfulness(clean, ctx_text),
         "answer_relevance": judge.answer_relevance(question, clean)}
    if answerable:
        s["context_precision"] = context_precision([judge.context_useful(question, reference, c["text"])
                                                    for c in contexts])
        s["context_recall"] = judge.context_recall(strip_markers(reference), ctx_text)
    parsed = parse_citations(answer, max(cited) if cited else 0)
    s.update(citation_scores(judge, parsed.sentence_cites, cited))
    return s


def score_answer(judge, question: str, payload: dict, reference: str, answerable: bool, expected_lang: str) -> dict:
    """Full score for one live API payload (used by benchmark_generation.py)."""
    contexts = payload.get("contexts", [])
    citations = payload.get("citations", [])
    nf = bool(payload.get("not_found"))
    s = deterministic_scores(payload["answer"], nf, answerable, expected_lang, citations, contexts,
                             payload.get("grounding", {}))
    if nf:
        return s
    if answerable:
        s.update(overlap_scores(payload["answer"], reference))
    if judge is not None:
        s.update(judge_scores(judge, question, payload["answer"], reference, answerable, citations, contexts))
    return s


# ----------------------------------------------------------------------------------------- reports
SUMMARY_KEYS = ["faithfulness", "answer_relevance", "context_precision", "context_recall", "citation_recall",
                "citation_precision", "citation_validity", "number_accuracy", "rouge_l", "chrf_sent",
                "language_correct", "untranslated"]


def summarize(rows: list[dict]) -> dict:
    out = {"n": len(rows)}
    for k in SUMMARY_KEYS:
        vals = [r["s"][k] for r in rows if k in r["s"]]
        if vals:
            out[k] = round(mean(vals), 4)
            if k in ("faithfulness", "answer_relevance"):
                out[f"{k}_ci95"] = [round(x, 4) for x in bootstrap_ci(vals)]
    ans = [r for r in rows if r["s"]["answerable"]]
    una = [r for r in rows if not r["s"]["answerable"]]
    answered = [r for r in ans if not r["s"]["not_found"]]
    if answered and all("faithfulness" in r["s"] for r in answered):
        out["hallucination_rate_answerable"] = round(mean([float(r["s"]["faithfulness"] < 1.0) for r in answered]), 4)
    if una:
        out["hallucination_rate_unanswerable"] = round(mean([float(not r["s"]["not_found"]) for r in una]), 4)
    tp = sum(1 for r in una if r["s"]["not_found"])
    fp = sum(1 for r in ans if r["s"]["not_found"])
    fn = sum(1 for r in una if not r["s"]["not_found"])
    p = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    out["not_found"] = {"precision": round(p, 4), "recall": round(rc, 4),
                        "f1": round(2 * p * rc / (p + rc), 4) if p + rc else 0.0,
                        "false_abstain_rate": round(fp / len(ans), 4) if ans else 0.0}
    out.update(corpus_bleu_chrf([r["answer"] for r in answered], [r["reference"] for r in answered]))
    return out


def report_for(rows: list[dict]) -> dict:
    by_bucket = defaultdict(list)
    for r in rows:
        by_bucket[r["bucket"]].append(r)
    return {"overall": summarize(rows), "buckets": {b: summarize(v) for b, v in sorted(by_bucket.items())}}


def rewrite_summary(rows: list[dict], judged: bool) -> dict:
    """Interactive-only: rewriting quality and language handling on switch turns."""
    fu = [r for r in rows if r["tags"]]
    sw = [r for r in rows if r["s"].get("switch_turn")]
    eq = [r["s"]["rewrite_equivalent"] for r in fu if "rewrite_equivalent" in r["s"]]
    chrf = [r["s"]["rewrite_chrf"] for r in fu if r["s"].get("rewrite_chrf") is not None]
    return {"followup_turns": len(fu),
            "rewrite_chrf": round(mean(chrf), 2) if chrf else None,
            "rewrite_equivalence": round(mean(eq), 4) if judged and eq else None,
            "rewrite_skipped_share": round(mean([float(r["rewrite_skipped"]) for r in fu]), 4) if fu else None,
            "switch_turns": len(sw),
            "language_correct_on_switch": round(mean([r["s"]["language_correct"] for r in sw]), 4) if sw else None}


def build_report(rows: list[dict], header: dict, judged: bool) -> dict:
    """Report dict (``generation_<profile>.json``) from scored per-example rows."""
    rep = dict(header)
    smart = [r for r in rows if r["mode"] == "smart_ai_search"]
    inter = [r for r in rows if r["mode"] == "interactive"]
    if smart:
        rep["smart_ai_search"] = report_for(smart)
    if inter:
        rep["interactive"] = report_for(inter)
        rep["interactive_rewrite"] = rewrite_summary(inter, judged)
    return rep


def to_md(rep: dict) -> str:
    lines = [f"# Generation report — profile `{rep['profile']}` (judge: {rep['judge']})", ""]
    if rep.get("judged_at"):
        lines += [f"Judge metrics added offline on {rep['judged_at']} by `scripts/judge_outputs.py`.", ""]
    for mode in ("smart_ai_search", "interactive"):
        if mode not in rep:
            continue
        o = rep[mode]["overall"]
        lines += [f"## {mode}", "", "| Metric | Value |", "|---|---|"]
        for k, v in o.items():
            if not k.endswith("_ci95"):
                lines.append(f"| {k} | {json.dumps(v) if isinstance(v, dict) else v} |")
        lines += ["", "| Bucket | n | faithfulness | relevance | language | number acc. | chrF | not-found F1 |",
                  "|---|---|---|---|---|---|---|---|"]
        for b, m in rep[mode]["buckets"].items():
            lines.append(f"| {b} | {m['n']} | {m.get('faithfulness', '-')} | {m.get('answer_relevance', '-')} | "
                         f"{m.get('language_correct', '-')} | {m.get('number_accuracy', '-')} | {m.get('chrf', '-')} | "
                         f"{m['not_found']['f1']} |")
        lines.append("")
    if "interactive_rewrite" in rep:
        lines += ["## Rewriting", "", json.dumps(rep["interactive_rewrite"], ensure_ascii=False), ""]
    return "\n".join(lines)
