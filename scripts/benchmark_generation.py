#!/usr/bin/env python
"""Generation quality for Smart AI Search and Interactive AI Search on held-out data.

    python scripts/benchmark_generation.py --profile base --judge none        # pass 1, stack running (L4)
    python scripts/judge_outputs.py --profiles base                           # pass 2, judge alone on the L4
    python scripts/benchmark_generation.py --profile finetuned --judge openai  # one pass (judge on another GPU)
    python scripts/benchmark_generation.py --profile mock --judge heuristic   # CPU smoke (HAMS_PROFILE=mock)

On one L4 the 24B judge cannot run next to the serving stack: use the two-pass flow
(``uv run tasks.py bench --profile <p>`` then ``uv run tasks.py judge``). Metric definitions live in
hams_rag/eval/generation.py and are shared with scripts/judge_outputs.py.

Metrics (per bucket and overall; see hams_rag/eval/judge.py for exact definitions):
  faithfulness, answer_relevance, context_precision, context_recall      (judge)
  citation_recall, citation_precision (ALCE), citation_validity           (judge / deterministic)
  hallucination_rate_answerable  = answered questions with faithfulness < 1
  hallucination_rate_unanswerable = unanswerable questions that were answered (fabrication)
  not_found precision / recall / F1
  number_accuracy                 = answers whose numbers all appear in cited chunks
  bleu, chrf (sacrebleu), rouge_l (Arabic-safe) vs reference answers
  language_correctness, untranslated_rate
Interactive adds: rewrite equivalence (judge), rewrite chrF vs gold, language correctness on switch turns.
Writes results/generation_<profile>.json, results/generation_report_<profile>.md and
results/generation_outputs_<profile>.jsonl (per example; used by error_analysis + human eval).
"""
import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path

import _bootstrap

from hams_rag.config import load_settings
from hams_rag.eval.generation import build_report, score_answer, to_md
from hams_rag.eval.judge import build_judge
from hams_rag.eval.text_metrics import sentence_chrf
from hams_rag.runtime import Runtime
from hams_rag.training.common import read_jsonl

ROOT = Path(_bootstrap.ROOT)


async def run_smart(rt, judge, qa):
    rows = []
    for q in qa:
        payload = await rt.smart.answer(q["question"], use_cache=False, include_contexts=True)
        s = score_answer(judge, q["question"], payload, q["reference_answer"], q["answerable"],
                         payload["response_language"])
        rows.append({"id": q["qa_id"], "mode": "smart_ai_search", "bucket": q["bucket"], "tags": q["tags"],
                     "question": q["question"], "answer": payload["answer"], "reference": q["reference_answer"],
                     "citations": payload["citations"], "contexts": payload.get("contexts", []),
                     "gold_chunk_ids": q["gold_chunk_ids"], "grounding": payload.get("grounding", {}),
                     "latency_ms": payload["latency_ms"], "s": s})
    return rows


async def run_interactive(rt, judge, convs):
    rows = []
    for c in convs:
        sid = None
        prev_lang = None
        for i, t in enumerate(c["turns"], start=1):
            p = await rt.interactive.answer(t["query"], sid, include_contexts=True)
            sid = p["session_id"]
            s = score_answer(judge, t["query"], p, t["reference_answer"], True, t["language"])
            s["switch_turn"] = prev_lang is not None and prev_lang != t["language"]
            s["rewrite_chrf"] = sentence_chrf(p["rewritten_query"], t["gold_rewrite"]) if i > 1 else None
            if judge is not None and i > 1:
                s["rewrite_equivalent"] = float(judge.same_query(p["rewritten_query"], t["gold_rewrite"]))
            rows.append({"id": f"{c['conversation_id']}#{i}", "mode": "interactive", "bucket": t["language"],
                         "tags": ["followup"] if i > 1 else [], "question": t["query"],
                         "rewritten": p["rewritten_query"], "gold_rewrite": t["gold_rewrite"],
                         "rewrite_skipped": p["rewrite_skipped"], "answer": p["answer"],
                         "reference": t["reference_answer"], "citations": p["citations"],
                         "contexts": p.get("contexts", []), "gold_chunk_ids": t["gold_chunk_ids"],
                         "suggested_followups": p["suggested_followups"], "latency_ms": p["latency_ms"], "s": s})
            prev_lang = t["language"]
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--modes", nargs="*", default=["smart_ai_search", "interactive"])
    ap.add_argument("--judge", choices=["none", "heuristic", "openai"], default="heuristic")
    ap.add_argument("--judge-url", default="http://localhost:8003/v1")
    ap.add_argument("--judge-model", default="hams-judge", help="served name of the judge (see docker-compose.yml)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--data-dir", default="data")
    args = ap.parse_args()

    settings = load_settings(profile=args.profile)
    rt = Runtime(settings)
    judge = build_judge(args.judge, args.judge_url, args.judge_model)
    header = {"profile": settings.profile,
              "judge": f"{args.judge}:{args.judge_model if args.judge == 'openai' else ''}",
              "split": args.split, "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
              "models": {"embedder": rt.embedder.model_id, "reranker": rt.reranker.model_id, "llm": rt.llm.model_id}}
    outputs = []
    if "smart_ai_search" in args.modes:
        qa = read_jsonl(ROOT / args.data_dir / f"qa_{args.split}.jsonl")[: args.limit]
        outputs += asyncio.run(run_smart(rt, judge, qa))
    if "interactive" in args.modes:
        convs = read_jsonl(ROOT / args.data_dir / f"conversations_{args.split}.jsonl")[: args.limit]
        outputs += asyncio.run(run_interactive(rt, judge, convs))
    rep = build_report(outputs, header, judged=judge is not None)
    out_dir = settings.paths.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"generation_{settings.profile}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / f"generation_report_{settings.profile}.md").write_text(to_md(rep), encoding="utf-8")
    with open(out_dir / f"generation_outputs_{settings.profile}.jsonl", "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in outputs)
    for mode in ("smart_ai_search", "interactive"):
        if mode in rep:
            o = rep[mode]["overall"]
            print(mode, {k: o.get(k) for k in ("n", "faithfulness", "answer_relevance", "language_correct",
                                                 "number_accuracy", "chrf", "not_found")})


if __name__ == "__main__":
    main()
