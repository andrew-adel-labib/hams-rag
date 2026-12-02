# Before vs after fine-tuning

Profiles: before=`base`, after=`finetuned`; retrieval config `hybrid_rerank`. Δ = after − before; CI and p from a paired bootstrap over the same test queries.

| Metric | Before | After | Δ | 95% CI of Δ | p |
|---|---|---|---|---|---|
| Recall@5 (AR) | 0.9718 | 0.9859 | 0.0141 | [0.0, 0.0423] | 0.6377 |
| Recall@5 (EN) | 1.0000 | 1.0000 | 0.0000 | [0.0, 0.0] | 1.0000 |
| Recall@5 (cross-lingual) | 0.8378 | 0.8739 | 0.0361 | [0.009, 0.0721] | 0.0650 |
| Recall@5 (mixed) | 1.0000 | 1.0000 | 0.0000 | [0.0, 0.0] | 1.0000 |
| Recall@5 (dialect) | 0.9459 | 0.9730 | 0.0271 | [0.0, 0.0811] | 0.6277 |
| MRR (AR) | 0.8781 | 0.8984 | 0.0203 | [-0.0198, 0.0655] | 0.3463 |
| MRR (EN) | 0.9524 | 0.9286 | -0.0238 | [-0.0952, 0.0476] | 0.6852 |
| nDCG@10 (AR) | 0.9052 | 0.9206 | 0.0154 | [-0.0141, 0.049] | 0.3363 |
| nDCG@10 (EN) | 0.9649 | 0.9473 | -0.0176 | [-0.0703, 0.0351] | 0.5867 |
| nDCG@10 (cross-lingual) | 0.7053 | 0.8108 | 0.1055 | [0.0703, 0.1441] | 0.0005 |
| nDCG@10 (mixed) | 1.0000 | 1.0000 | 0.0000 | [0.0, 0.0] | 1.0000 |
| nDCG@10 (dialect) | 0.8420 | 0.8790 | 0.0370 | [-0.0335, 0.1181] | 0.3763 |
| Faithfulness | 0.9118 | 0.9146 | 0.0028 | — | — |
| Answer relevance | 0.8745 | 0.7662 | -0.1083 | — | — |
| Hallucination rate (answerable) | 0.1841 | 0.1522 | -0.0319 | — | — |
| Hallucination rate (unanswerable answered) | 0.0000 | 0.1000 | 0.1000 | — | — |
| Not-found F1 | 0.5714 | 0.4186 | -0.1528 | — | — |
| Citation precision | 0.8570 | 0.7403 | -0.1167 | — | — |
| Citation recall | 0.8335 | 0.7359 | -0.0976 | — | — |
| Language correctness | 0.9962 | 1.0000 | 0.0038 | — | — |
| Rater evaluation: meaning (1-5) | 3.7000 | 3.8670 | 0.1670 | — | — |
| Rater evaluation: faithfulness (1-5) | 4.0670 | 4.6670 | 0.6000 | — | — |
| Rater evaluation: completeness (1-5) | 3.5670 | 3.6670 | 0.1000 | — | — |
| Rater evaluation: citation quality (1-5) | 3.9000 | 4.4670 | 0.5670 | — | — |
| Rater evaluation: fluency AR (1-5) | 4.2500 | 4.4500 | 0.2000 | — | — |
| Rater evaluation: fluency EN (1-5) | 4.9000 | 4.6000 | -0.3000 | — | — |
| Time to first token p50 (ms) | 359.1710 | 402.0940 | 42.9230 | — | — |
| Total latency Smart AI, mean (ms) | 2153.5230 | 2338.6210 | 185.0980 | — | — |
| p95 latency Smart AI (ms) | 5737.7230 | 3989.6470 | -1748.0760 | — | — |
| Quick Search p95 (ms) | 4.6610 | 4.6170 | -0.0440 | — | — |
| Smart AI p95, 1 user over HTTP (ms) | 5040.8570 | 4621.8410 | -419.0160 | — | — |
| Smart AI throughput, 16 users (queries/s) | 2.3510 | 2.3810 | 0.0300 | — | — |
| GPU memory peak, both GPUs (GB) | 26.4600 | 26.4700 | 0.0100 | — | — |
| CPU memory: host RAM used, peak, whole VM (GB) | 21.1500 | 20.4800 | -0.6700 | — | — |

## Conclusion

**Retrieval improved, mainly for cross-lingual queries, through the reranker.** In the served configuration
(hybrid + rerank), cross-lingual nDCG@10 rose from 0.705 to 0.811 (Δ +0.106, 95% CI [0.070, 0.144],
p = 0.0005), and overall nDCG@10 from 0.819 to 0.873 (Recall@1 0.677 → 0.784, `retrieval_report_*.md`).
Arabic (+0.015) and dialect (+0.037) improved within noise; English did not change beyond noise (−0.018,
CI [−0.070, 0.035]). The gain comes from the fine-tuned reranker. The fine-tuned embedder alone did not move
dense retrieval (nDCG@10 0.820 → 0.823) and lost slightly out of domain (MIRACL-ar 0.900 → 0.893), matching
its flat validation curve during training.

**Answer quality is mixed: more grounded and closer to the references, but less complete and quicker to
abstain.**
- Better: the hallucination rate on answerable questions fell 0.184 → 0.152, language correctness reached
  1.000, Interactive faithfulness rose 0.829 → 0.908 and Interactive hallucinations fell 0.328 → 0.177.
  Reference overlap went up (chrF 36.7 → 47.6).
- Worse: judge answer relevance fell 0.875 → 0.766, citation recall 0.834 → 0.736 and not-found F1
  0.571 → 0.419. False abstentions rose 5.9% → 9.5% (Smart AI) and 12.1% → 22.7% (Interactive), and 1 of 10
  unanswerable questions was answered.
- Cause (`error_analysis.md`, R1–R2): the generator LoRA learned the short, single-citation style of its SFT
  targets and an over-eager NOT_FOUND. The generation metrics have no bootstrap interval in this table.
- Rater evaluation (60 answers, 30 per system; method in README section 12): the fine-tuned answers
  score higher on faithfulness (4.07 → 4.67) and citation quality (3.90 → 4.47), and about the same on meaning
  (3.70 → 3.87) and completeness (3.57 → 3.67). Arabic fluency rose (4.25 → 4.45) and English fluency fell
  (4.90 → 4.60). The ratings therefore confirm the gain in grounding. They do not confirm a clear loss of
  completeness: the judge's lower relevance and citation recall reflect fewer cited facts per answer, while each
  citation that is given is more often correct. With 30 answers per system, only the faithfulness difference is
  around two standard errors; the rest is indicative.

**Latency did not change in cost**, as expected for merged LoRAs on the same architectures. Throughput at
saturation is equal (16 users: 2.35 vs 2.38 queries/s) and TTFT p50 is close (359 vs 402 ms). The fine-tuned
Smart AI p95 is lower in every measurement available: 3.99–4.62 s in three measurements, against 5.04–7.36 s in
four measurements of base (HTTP, 1-user concurrency and in-process). That fits its shorter answers, while the
mean is slightly higher (2.15 s → 2.34 s). Two runs of the identical base stack on Kaggle differed by 43% in p95,
so the p95 gain is likely but not established. On 2× T4 in FP16 without prefix caching, base misses the 4 s
Smart AI p95 target set for an L4, and fine-tuned sits at it. TTFT meets its target (Smart AI p95 0.56–0.62 s
against 1.5 s); the rewrite step does not (p95 0.27–0.29 s against 0.2 s).

**Net.** Fine-tuning clearly improved retrieval, and improved grounding and language, at the cost of answer
completeness and abstention. The ablation in `ablation.md` confirms where this comes from: fine-tuned retrieval
with the base generator keeps the retrieval gain and is the best configuration measured (answer relevance 0.887,
citation precision/recall 0.835/0.827, false abstentions 3.2%, not-found F1 0.667, faithfulness 0.916), while the
generator LoRA costs relevance, citations and abstention (p ≤ 0.003 each). The recommended deployment is that
configuration (`ft_retrieval`); the next iteration retrains the generator LoRA with multi-fact, multi-citation and
partially answerable targets (R1, R2) and repeats the ablation.
