# Generation report — profile `base` (judge: openai:hams-judge (stelterlab/Mistral-Small-24B-Instruct-2501-AWQ))

Judge metrics added offline on 2026-11-29T18:48:00+00:00 by `scripts/judge_outputs.py`.

## smart_ai_search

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

## interactive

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

## Rewriting

{"followup_turns": 36, "rewrite_chrf": 13.16, "rewrite_equivalence": 0.3611, "rewrite_skipped_share": 0.0, "switch_turns": 10, "language_correct_on_switch": 0.9}
