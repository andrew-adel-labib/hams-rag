# Ablation: fine-tuned retrieval with the base generator

Same test questions, same hardware and settings, same judge for all three profiles. Profiles:

- `base`: base
- `finetuned`: fine-tuned (all)
- `ft_retrieval`: fine-tuned retrieval + base generator

Δ columns: paired bootstrap over the same questions (2,000 resamples), 95% CI and two-sided p.
`ft_retrieval − base` = effect of fine-tuned retrieval on the answers; `finetuned − ft_retrieval` = effect of the generator LoRA.

## smart_ai_search (264 questions)

| Metric | base | finetuned | ft_retrieval | Δ ft_retrieval − base | Δ finetuned − ft_retrieval |
|---|---|---|---|---|---|
| Faithfulness | 0.9118 | 0.9146 | 0.9163 | +0.0150 [-0.0144, +0.0455], p 0.2939 | -0.0067 [-0.0465, +0.0316], p 0.7176 |
| Answer relevance | 0.8745 | 0.7662 | 0.8866 | +0.0127 [-0.0063, +0.0338], p 0.2404 | -0.1169 [-0.1623, -0.0736], p 0.0005 |
| Citation precision | 0.8570 | 0.7403 | 0.8352 | -0.0096 [-0.0428, +0.0233], p 0.5787 | -0.1052 [-0.1701, -0.0405], p 0.0015 |
| Citation recall | 0.8335 | 0.7359 | 0.8269 | +0.0040 [-0.0303, +0.0391], p 0.8296 | -0.1006 [-0.1684, -0.0335], p 0.0030 |
| chrF (sentence) | 35.3077 | 48.1817 | 35.0052 | -0.2709 [-1.4410, +0.9481], p 0.6592 | +12.9301 [+10.1830, +15.4268], p 0.0005 |
| Language correctness | 0.9962 | 1.0000 | 0.9924 | -0.0038 [-0.0114, +0.0000], p 0.6237 | +0.0076 [+0.0000, +0.0189], p 0.2689 |
| False-abstain rate (answerable) | 0.0591 | 0.0945 | 0.0315 | -0.0276 [-0.0551, -0.0039], p 0.0330 | +0.0630 [+0.0354, +0.0945], p 0.0005 |
| Hallucination rate (answered, answerable) | 0.1841 | 0.1522 | 0.1667 | — | — |
| Unanswerable questions answered | 0.0000 | 0.1000 | 0.1000 | — | — |
| Not-found F1 | 0.5714 | 0.4186 | 0.6667 | — | — |
| BLEU / chrF (corpus) | 13.34 / 36.72 | 25.62 / 47.61 | 14.27 / 35.56 | — | — |

## interactive (66 questions)

| Metric | base | finetuned | ft_retrieval | Δ ft_retrieval − base | Δ finetuned − ft_retrieval |
|---|---|---|---|---|---|
| Faithfulness | 0.8287 | 0.9082 | 0.8584 | +0.0575 [-0.0263, +0.1476], p 0.1919 | +0.0268 [-0.0641, +0.1113], p 0.5492 |
| Answer relevance | 0.8448 | 0.7549 | 0.8361 | +0.0273 [-0.0455, +0.1000], p 0.4568 | -0.1000 [-0.2000, -0.0100], p 0.0480 |
| Citation precision | 0.8055 | 0.8039 | 0.7596 | +0.0036 [-0.1161, +0.1188], p 0.9560 | -0.0067 [-0.1350, +0.1117], p 0.9300 |
| Citation recall | 0.7184 | 0.7941 | 0.6814 | +0.0015 [-0.1121, +0.1167], p 0.9820 | +0.0620 [-0.0767, +0.1900], p 0.3778 |
| chrF (sentence) | 37.0950 | 47.3096 | 40.6497 | +2.9969 [-1.6811, +8.1902], p 0.2384 | +5.3978 [-0.7792, +11.1462], p 0.0770 |
| Language correctness | 0.9545 | 0.9545 | 0.9545 | +0.0000 [+0.0000, +0.0000], p 1.0000 | +0.0000 [+0.0000, +0.0000], p 1.0000 |
| False-abstain rate (answerable) | 0.1212 | 0.2273 | 0.0758 | -0.0455 [-0.1364, +0.0455], p 0.3483 | +0.1515 [+0.0606, +0.2576], p 0.0035 |
| Hallucination rate (answered, answerable) | 0.3276 | 0.1765 | 0.2951 | — | — |
| Unanswerable questions answered | — | — | — | — | — |
| Not-found F1 | 0.0000 | 0.0000 | 0.0000 | — | — |
| BLEU / chrF (corpus) | 11.5 / 37.44 | 26.59 / 46.21 | 13.89 / 41.51 | — | — |

## Latency while generating the test answers (in process, one request at a time, ms)

| Mode | Profile | n | total p50 | total p95 | TTFT p50 |
|---|---|---|---|---|---|
| smart_ai_search | base | 264 | 1,553 | 5,267 | 367 |
| smart_ai_search | finetuned | 264 | 2,345 | 3,913 | 418 |
| smart_ai_search | ft_retrieval | 264 | 1,779 | 6,614 | 395 |
| interactive | base | 66 | 1,899 | 4,959 | 506 |
| interactive | finetuned | 66 | 2,444 | 3,891 | 590 |
| interactive | ft_retrieval | 66 | 3,070 | 6,733 | 596 |

These are the answers' own timings, so the three profiles are measured identically; the HTTP and concurrency figures for `base` and `finetuned` are in `latency_report.md` and `concurrency_report.md`.

## Retrieval (hybrid + rerank, test split)

| Profile | Recall@5 | nDCG@10 | Interactive nDCG@10 (rewriter) |
|---|---|---|---|
| base | 0.9134 | 0.8188 | 0.6263 |
| finetuned | 0.9370 | 0.8732 | 0.6761 |
| ft_retrieval | 0.9370 | 0.8732 | 0.6761 |

`ft_retrieval` uses the same embedder, reranker and rewriter as `finetuned`, so its retrieval rows should match `finetuned`; a difference would point to non-determinism in indexing.

## Conclusion

Run at commit `0e6638d` on the same Kaggle 2× T4 setup, with the same judge and test split as the before/after
runs; the code changes since `6faf9c3` do not touch retrieval or generation, and retrieval reproduced the
fine-tuned profile exactly (nDCG@10 0.873, Recall@5 0.937).

**Fine-tuned retrieval with the base generator is the best configuration measured.** It keeps the whole
retrieval gain of fine-tuning and the base generator's answer quality:

- Against `finetuned`, i.e. without the generator LoRA, Smart AI answer relevance is 0.887 instead of 0.766
  (LoRA effect −0.117, 95% CI [−0.162, −0.074], p = 0.0005), citation precision 0.835 instead of 0.740 and
  citation recall 0.827 instead of 0.736 (both p ≤ 0.003), and false abstentions 3.2% instead of 9.5%
  (p = 0.0005). Not-found F1 is 0.667 instead of 0.419. Faithfulness is the same (0.916 vs 0.915, p = 0.72).
- Against `base`, fine-tuned retrieval cuts false abstentions from 5.9% to 3.2% (Δ −0.028, CI [−0.055, −0.004],
  p = 0.033) and raises not-found F1 from 0.571 to 0.667. Faithfulness (+0.015), relevance (+0.013) and the
  citation metrics move within noise. The retrieval gain shows up in the answers mainly as fewer needless
  "not found" replies, consistent with the fine-tuned reranker ranking the right passage first more often
  (Recall@1 0.677 → 0.784).
- Interactive (66 turns) shows the same direction: without the LoRA, relevance 0.836 vs 0.755 (p = 0.048) and
  false abstentions 7.6% vs 22.7% (p = 0.0035).

**What the generator LoRA does.** Its only clearly significant effect is style: chrF against the reference
answers +12.9 (p = 0.0005), because it learned the short format of its training targets. It pays for that with
relevance, citation coverage and abstention. In its favour: a lower hallucination rate among answered
Interactive turns (0.177 vs 0.295; no interval, 66 turns) and Smart AI (0.152 vs 0.167); its Interactive
faithfulness advantage (0.908 vs 0.858) is not significant (p = 0.55).

**Unanswerable questions.** Both profiles with fine-tuned retrieval answered 1 of the 10 unanswerable test
questions (base: 0 of 10). With 10 questions this is a single item, not a measured rate.

**Latency: the price of the recommended configuration.** `ft_retrieval` runs the base generator, which writes
longer answers than the fine-tuned one. In the answer timings above (measured the same way for all three
profiles), Smart AI total p95 is 6.61 s for `ft_retrieval`, 5.27 s for `base` and 3.91 s for `finetuned`;
Interactive p95 is 6.73, 4.96 and 3.89 s. Only the fine-tuned generator stays under the 4 s target on the T4.
`ft_retrieval` was measured in a different Kaggle session than `base`, and two sessions of the identical base
stack once differed by 43% in p95, so its gap to `base` is not established; its gap to `finetuned` comes from
the generator and is consistent across both modes. The answer-token cap (optimization O17) is the direct lever.

**Recommendation.** Serve `ft_retrieval`: fine-tuned embedder, reranker and rewriter with the base Qwen3-4B
(`--profile ft_retrieval`). Keep the generator LoRA out until it has been retrained on multi-fact,
multi-citation and partially answerable targets (README section 15), then repeat this ablation.
