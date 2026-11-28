#!/usr/bin/env python
"""Fit reranker calibration (Platt scaling) and the abstention threshold tau on VALIDATION data.

    python scripts/calibrate_reranker.py --profile finetuned
    python scripts/calibrate_reranker.py --profile base        # the baseline gets its own calibration

1. For each validation query, run the serving retrieval (hybrid, reranked, gate disabled) and
   label every candidate (positive chunk = 1). Fit sigmoid(a*logit + b) on those pairs.
2. For the validation QA set (answerable + unanswerable), take the calibrated top-1 score and
   choose tau maximizing F1 of "unanswerable" detection with <= 5% wrongly-abstained answerables.
Writes configs/calibration_<profile>.yaml (auto-merged by load_settings) and
results/abstention_calibration_<profile>.json (curve, ECE before/after).
"""
import argparse
import asyncio
import json
from pathlib import Path

import _bootstrap
import yaml

from hams_rag.calibration import choose_abstain_threshold, expected_calibration_error, fit_platt, plausible_platt, sigmoid
from hams_rag.config import CONFIG_DIR, load_settings
from hams_rag.runtime import Runtime
from hams_rag.training.common import read_jsonl

ROOT = Path(_bootstrap.ROOT)


async def collect(rt, val, qa):
    rt.settings.reranker.abstain_threshold = -1.0  # gate off while collecting
    rt.settings.reranker.calib_a, rt.settings.reranker.calib_b = 1.0, 0.0
    logits, labels = [], []
    for e in val:
        res = await rt.retriever.retrieve(e["query"])
        pos = set(e["positive_chunk_ids"])
        for c in res.candidates:
            logits.append(c.rerank_logit)
            labels.append(1 if c.chunk.chunk_id in pos else 0)
    top_ans, top_una = [], []
    for q in qa:
        res = await rt.retriever.retrieve(q["question"])
        top = max((c.rerank_logit for c in res.candidates), default=-20.0)
        (top_ans if q["answerable"] else top_una).append(top)
    return logits, labels, top_ans, top_una


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--max-false-abstain", type=float, default=0.05)
    ap.add_argument("--data-dir", default="data")
    args = ap.parse_args()

    settings = load_settings(profile=args.profile)
    default_tau = settings.reranker.abstain_threshold
    rt = Runtime(settings)
    val = [e for e in read_jsonl(ROOT / args.data_dir / "validation.jsonl") if not e.get("aug_type")]
    qa = read_jsonl(ROOT / args.data_dir / "qa_validation.jsonl")
    logits, labels, top_ans, top_una = asyncio.run(collect(rt, val, qa))
    if not logits or sum(labels) == 0:
        raise SystemExit("no labelled candidates; build the index and data first")
    a, b = fit_platt(logits, labels)
    if not plausible_platt(a, b, logits):
        # Never ship a calibration that turns every relevance into 0/1: it silently disables the reranker
        # ordering and the abstention gate. Fall back to the raw sigmoid and say so.
        print(f"WARNING: implausible Platt fit a={a:.4g} b={b:.4g}; using the raw sigmoid (a=1, b=0)")
        a, b = 1.0, 0.0
    import numpy as np

    raw_p = sigmoid(np.array(logits))
    cal_p = sigmoid(a * np.array(logits) + b)
    cal = lambda xs: [float(x) for x in sigmoid(a * np.array(xs, dtype=float) + b)]
    choice = choose_abstain_threshold(cal(top_ans), cal(top_una), args.max_false_abstain)
    if top_una and choice["f1"] > 0:
        tau = choice["threshold"]
    else:
        tau = default_tau
        print(f"WARNING: no feasible threshold (unanswerable={len(top_una)}); keeping default tau={tau}")
    out_cfg = {"reranker": {"calib_a": round(a, 6), "calib_b": round(b, 6), "abstain_threshold": round(tau, 6)}}
    (CONFIG_DIR / f"calibration_{settings.profile}.yaml").write_text(yaml.safe_dump(out_cfg), encoding="utf-8")
    report = {"profile": settings.profile, "reranker": rt.reranker.model_id, "pairs": len(logits),
              "positives": int(sum(labels)), "platt": {"a": a, "b": b},
              "ece_raw_sigmoid": expected_calibration_error(raw_p, labels),
              "ece_calibrated": expected_calibration_error(cal_p, labels),
              "abstention": {k: v for k, v in choice.items() if k != "curve"},
              "answerable_n": len(top_ans), "unanswerable_n": len(top_una), "curve": choice["curve"]}
    out = settings.paths.results_dir / f"abstention_calibration_{settings.profile}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "curve"}, indent=2))


if __name__ == "__main__":
    main()
