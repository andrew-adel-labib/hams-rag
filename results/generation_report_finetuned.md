# Generation report — profile `finetuned` (judge: openai:hams-judge (stelterlab/Mistral-Small-24B-Instruct-2501-AWQ))

Judge metrics added offline on 2026-11-29T20:35:08+00:00 by `scripts/judge_outputs.py`.

## smart_ai_search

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

## interactive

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

## Rewriting

{"followup_turns": 36, "rewrite_chrf": 33.02, "rewrite_equivalence": 0.3333, "rewrite_skipped_share": 0.0, "switch_turns": 10, "language_correct_on_switch": 0.9}
