# Generation report — profile `ft_retrieval` (judge: openai:hams-judge (stelterlab/Mistral-Small-24B-Instruct-2501-AWQ))

Judge metrics added offline on 2026-11-30T04:06:11+00:00 by `scripts/judge_outputs.py`.

## smart_ai_search

| Metric | Value |
|---|---|
| n | 264 |
| faithfulness | 0.9163 |
| answer_relevance | 0.8866 |
| context_precision | 0.8837 |
| context_recall | 0.8938 |
| citation_recall | 0.8269 |
| citation_precision | 0.8352 |
| citation_validity | 1.0 |
| number_accuracy | 0.9757 |
| rouge_l | 0.356 |
| chrf_sent | 35.0052 |
| language_correct | 0.9924 |
| untranslated | 0.0038 |
| hallucination_rate_answerable | 0.1667 |
| hallucination_rate_unanswerable | 0.1 |
| not_found | {"precision": 0.5294, "recall": 0.9, "f1": 0.6667, "false_abstain_rate": 0.0315} |
| bleu | 14.27 |
| chrf | 35.56 |

| Bucket | n | faithfulness | relevance | language | number acc. | chrF | not-found F1 |
|---|---|---|---|---|---|---|---|
| ar | 76 | 0.9296 | 0.9155 | 1.0 | 0.9577 | 34.12 | 0.8 |
| dialect | 37 | 0.8386 | 0.8333 | 1.0 | 1.0 | 30.83 | 0.0 |
| en | 26 | 0.8913 | 0.9048 | 1.0 | 1.0 | 43.5 | 1.0 |
| mixed | 14 | 0.9643 | 0.8929 | 0.9286 | 1.0 | 49.91 | 0.0 |
| xl_ar2en | 22 | 0.9167 | 0.9286 | 0.9545 | 1.0 | 36.64 | 0.0 |
| xl_en2ar | 89 | 0.9364 | 0.869 | 1.0 | 0.9643 | 34.23 | 0.0 |

## interactive

| Metric | Value |
|---|---|
| n | 66 |
| faithfulness | 0.8584 |
| answer_relevance | 0.8361 |
| context_precision | 0.7308 |
| context_recall | 0.7609 |
| citation_recall | 0.6814 |
| citation_precision | 0.7596 |
| citation_validity | 1.0 |
| number_accuracy | 0.918 |
| rouge_l | 0.373 |
| chrf_sent | 40.6497 |
| language_correct | 0.9545 |
| untranslated | 0.0606 |
| hallucination_rate_answerable | 0.2951 |
| not_found | {"precision": 0.0, "recall": 0.0, "f1": 0.0, "false_abstain_rate": 0.0758} |
| bleu | 13.89 |
| chrf | 41.51 |

| Bucket | n | faithfulness | relevance | language | number acc. | chrF | not-found F1 |
|---|---|---|---|---|---|---|---|
| ar | 30 | 0.8383 | 0.8333 | 0.9 | 0.963 | 39.66 | 0.0 |
| en | 36 | 0.8743 | 0.8382 | 1.0 | 0.8824 | 42.58 | 0.0 |

## Rewriting

{"followup_turns": 36, "rewrite_chrf": 41.46, "rewrite_equivalence": 0.3611, "rewrite_skipped_share": 0.0, "switch_turns": 10, "language_correct_on_switch": 0.9}
