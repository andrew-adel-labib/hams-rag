# Generation report

Before fine-tuning = profile `base`; after = profile `finetuned`. Same hardware, code, settings and test split (README sections 7.1 and 12). Judge: openai:hams-judge (stelterlab/Mistral-Small-24B-Instruct-2501-AWQ) (the same for both profiles). Answers are generated on the held-out QA test split.

## smart_ai_search

| Metric | Before | After | Δ |
|---|---|---|---|
| n | 264 | 264 | - |
| faithfulness | 0.9118 | 0.9146 | +0.0028 |
| answer_relevance | 0.8745 | 0.7662 | -0.1083 |
| context_precision | 0.8412 | 0.8949 | +0.0537 |
| context_recall | 0.8842 | 0.9045 | +0.0203 |
| citation_precision | 0.857 | 0.7403 | -0.1167 |
| citation_recall | 0.8335 | 0.7359 | -0.0976 |
| citation_validity | 1 | 1 | +0.0000 |
| hallucination_rate_answerable | 0.1841 | 0.1522 | -0.0319 |
| hallucination_rate_unanswerable | 0 | 0.1 | +0.1000 |
| number_accuracy | 0.9874 | 0.9913 | +0.0039 |
| language_correct | 0.9962 | 1 | +0.0038 |
| untranslated | 0.0076 | 0 | -0.0076 |
| bleu | 13.34 | 25.62 | +12.2800 |
| chrf | 36.72 | 47.61 | +10.8900 |
| rouge_l | 0.3551 | 0.482 | +0.1269 |
| not_found precision | 0.4 | 0.2727 | -0.1273 |
| not_found recall | 1 | 0.9 | -0.1000 |
| not_found f1 | 0.5714 | 0.4186 | -0.1528 |
| not_found false_abstain_rate | 0.0591 | 0.0945 | +0.0354 |

## interactive

| Metric | Before | After | Δ |
|---|---|---|---|
| n | 66 | 66 | - |
| faithfulness | 0.8287 | 0.9082 | +0.0795 |
| answer_relevance | 0.8448 | 0.7549 | -0.0899 |
| context_precision | 0.7198 | 0.8261 | +0.1063 |
| context_recall | 0.7106 | 0.8366 | +0.1260 |
| citation_precision | 0.8055 | 0.8039 | -0.0016 |
| citation_recall | 0.7184 | 0.7941 | +0.0757 |
| citation_validity | 1 | 1 | +0.0000 |
| hallucination_rate_answerable | 0.3276 | 0.1765 | -0.1511 |
| number_accuracy | 0.9138 | 0.9608 | +0.0470 |
| language_correct | 0.9545 | 0.9545 | +0.0000 |
| untranslated | 0.0606 | 0.0455 | -0.0151 |
| bleu | 11.5 | 26.59 | +15.0900 |
| chrf | 37.44 | 46.21 | +8.7700 |
| rouge_l | 0.3403 | 0.4732 | +0.1329 |
| not_found precision | 0 | 0 | +0.0000 |
| not_found recall | 0 | 0 | +0.0000 |
| not_found f1 | 0 | 0 | +0.0000 |
| not_found false_abstain_rate | 0.1212 | 0.2273 | +0.1061 |

## Query rewriting (Interactive)

| Metric | Before | After |
|---|---|---|
| followup_turns | 36 | 36 |
| language_correct_on_switch | 0.9 | 0.9 |
| rewrite_chrf | 13.16 | 33.02 |
| rewrite_equivalence | 0.3611 | 0.3333 |
| rewrite_skipped_share | 0 | 0 |
| switch_turns | 10 | 10 |

## Full report: before (base)

Source: `results/generation_report_base.md`.


Judge metrics added offline on 2026-11-29T18:48:00+00:00 by `scripts/judge_outputs.py`.

### smart_ai_search

| Metric | Value |
|---|---|
| n | 264 |
| faithfulness | 0.9118 |
| answer_relevance | 0.8745 |
| context_precision | 0.8412 |
| context_recall | 0.8842 |
| citation_recall | 0.8335 |
| citation_precision | 0.857 |
| citation_validity | 1.0 |
| number_accuracy | 0.9874 |
| rouge_l | 0.3551 |
| chrf_sent | 35.3077 |
| language_correct | 0.9962 |
| untranslated | 0.0076 |
| hallucination_rate_answerable | 0.1841 |
| hallucination_rate_unanswerable | 0.0 |
| not_found | {"precision": 0.4, "recall": 1.0, "f1": 0.5714, "false_abstain_rate": 0.0591} |
| bleu | 13.34 |
| chrf | 36.72 |

| Bucket | n | faithfulness | relevance | language | number acc. | chrF | not-found F1 |
|---|---|---|---|---|---|---|---|
| ar | 76 | 0.8802 | 0.9143 | 1.0 | 1.0 | 34.52 | 0.9091 |
| dialect | 37 | 0.9007 | 0.7857 | 1.0 | 0.9714 | 32.19 | 0.0 |
| en | 26 | 0.9405 | 0.9286 | 1.0 | 1.0 | 44.65 | 1.0 |
| mixed | 14 | 1.0 | 0.8571 | 0.9286 | 1.0 | 52.28 | 0.0 |
| xl_ar2en | 22 | 0.9167 | 0.9286 | 1.0 | 1.0 | 32.69 | 0.0 |
| xl_en2ar | 89 | 0.9202 | 0.8526 | 1.0 | 0.9744 | 36.51 | 0.0 |

### interactive

| Metric | Value |
|---|---|
| n | 66 |
| faithfulness | 0.8287 |
| answer_relevance | 0.8448 |
| context_precision | 0.7198 |
| context_recall | 0.7106 |
| citation_recall | 0.7184 |
| citation_precision | 0.8055 |
| citation_validity | 1.0 |
| number_accuracy | 0.9138 |
| rouge_l | 0.3403 |
| chrf_sent | 37.095 |
| language_correct | 0.9545 |
| untranslated | 0.0606 |
| hallucination_rate_answerable | 0.3276 |
| not_found | {"precision": 0.0, "recall": 0.0, "f1": 0.0, "false_abstain_rate": 0.1212} |
| bleu | 11.5 |
| chrf | 37.44 |

| Bucket | n | faithfulness | relevance | language | number acc. | chrF | not-found F1 |
|---|---|---|---|---|---|---|---|
| ar | 30 | 0.8215 | 0.8519 | 0.9 | 0.8889 | 31.47 | 0.0 |
| en | 36 | 0.8349 | 0.8387 | 1.0 | 0.9355 | 41.37 | 0.0 |

### Rewriting

{"followup_turns": 36, "rewrite_chrf": 13.16, "rewrite_equivalence": 0.3611, "rewrite_skipped_share": 0.0, "switch_turns": 10, "language_correct_on_switch": 0.9}


## Full report: after (finetuned)

Source: `results/generation_report_finetuned.md`.


Judge metrics added offline on 2026-11-29T20:35:08+00:00 by `scripts/judge_outputs.py`.

### smart_ai_search

| Metric | Value |
|---|---|
| n | 264 |
| faithfulness | 0.9146 |
| answer_relevance | 0.7662 |
| context_precision | 0.8949 |
| context_recall | 0.9045 |
| citation_recall | 0.7359 |
| citation_precision | 0.7403 |
| citation_validity | 1.0 |
| number_accuracy | 0.9913 |
| rouge_l | 0.482 |
| chrf_sent | 48.1817 |
| language_correct | 1.0 |
| untranslated | 0.0 |
| hallucination_rate_answerable | 0.1522 |
| hallucination_rate_unanswerable | 0.1 |
| not_found | {"precision": 0.2727, "recall": 0.9, "f1": 0.4186, "false_abstain_rate": 0.0945} |
| bleu | 25.62 |
| chrf | 47.61 |

| Bucket | n | faithfulness | relevance | language | number acc. | chrF | not-found F1 |
|---|---|---|---|---|---|---|---|
| ar | 76 | 0.9377 | 0.7615 | 1.0 | 1.0 | 44.0 | 0.5 |
| dialect | 37 | 0.9389 | 0.7903 | 1.0 | 1.0 | 46.48 | 0.0 |
| en | 26 | 0.9127 | 0.7857 | 1.0 | 1.0 | 61.63 | 1.0 |
| mixed | 14 | 0.8736 | 0.7692 | 1.0 | 1.0 | 52.65 | 0.0 |
| xl_ar2en | 22 | 0.8684 | 0.8158 | 1.0 | 1.0 | 43.77 | 0.0 |
| xl_en2ar | 89 | 0.9046 | 0.7439 | 1.0 | 0.9756 | 47.45 | 0.0 |

### interactive

| Metric | Value |
|---|---|
| n | 66 |
| faithfulness | 0.9082 |
| answer_relevance | 0.7549 |
| context_precision | 0.8261 |
| context_recall | 0.8366 |
| citation_recall | 0.7941 |
| citation_precision | 0.8039 |
| citation_validity | 1.0 |
| number_accuracy | 0.9608 |
| rouge_l | 0.4732 |
| chrf_sent | 47.3096 |
| language_correct | 0.9545 |
| untranslated | 0.0455 |
| hallucination_rate_answerable | 0.1765 |
| not_found | {"precision": 0.0, "recall": 0.0, "f1": 0.0, "false_abstain_rate": 0.2273} |
| bleu | 26.59 |
| chrf | 46.21 |

| Bucket | n | faithfulness | relevance | language | number acc. | chrF | not-found F1 |
|---|---|---|---|---|---|---|---|
| ar | 30 | 0.9239 | 0.7609 | 0.9 | 1.0 | 42.96 | 0.0 |
| en | 36 | 0.8952 | 0.75 | 1.0 | 0.9286 | 48.4 | 0.0 |

### Rewriting

{"followup_turns": 36, "rewrite_chrf": 33.02, "rewrite_equivalence": 0.3333, "rewrite_skipped_share": 0.0, "switch_turns": 10, "language_correct_on_switch": 0.9}

