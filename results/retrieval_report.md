# Retrieval report

Before fine-tuning = profile `base`; after = profile `finetuned`. Same hardware, code, settings and test split (README sections 7.1 and 12). Held-out test split: 254 queries, never used in training.

Search mode ↔ retrieval configuration: Quick Search = `bm25`; Smart AI and Interactive = `hybrid_rerank` (Interactive on the rewritten follow-up, see below). `dense` and `hybrid` are the ablations the brief asks for.

## All configurations, overall

| Config | Used by | Profile | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR@10 | nDCG@10 | Hit@5 |
|---|---|---|---|---|---|---|---|---|---|
| bm25 | Quick Search | base | 0.4173 | 0.5591 | 0.5748 | 0.5827 | 0.4773 | 0.5014 | 0.5591 |
| bm25 | Quick Search | finetuned | 0.4173 | 0.5591 | 0.5748 | 0.5827 | 0.4773 | 0.5014 | 0.5591 |
| dense | dense only (ablation) | base | 0.6496 | 0.9252 | 0.9606 | 0.9724 | 0.7739 | 0.8204 | 0.9252 |
| dense | dense only (ablation) | finetuned | 0.6575 | 0.937 | 0.9488 | 0.9646 | 0.7799 | 0.8227 | 0.937 |
| hybrid | hybrid, no rerank (ablation) | base | 0.4528 | 0.6142 | 0.7598 | 0.9252 | 0.5333 | 0.5858 | 0.6142 |
| hybrid | hybrid, no rerank (ablation) | finetuned | 0.4488 | 0.6142 | 0.7598 | 0.937 | 0.5318 | 0.5847 | 0.6142 |
| hybrid_rerank | Smart AI / Interactive | base | 0.6772 | 0.9134 | 0.9252 | 0.9252 | 0.7827 | 0.8188 | 0.9134 |
| hybrid_rerank | Smart AI / Interactive | finetuned | 0.7835 | 0.937 | 0.937 | 0.937 | 0.8512 | 0.8732 | 0.937 |

## bm25 (Quick Search) per language bucket

| Bucket | n | Recall@5 before | after | MRR@10 before | after | nDCG@10 before | after | Δ nDCG@10 |
|---|---|---|---|---|---|---|---|---|
| ar | 71 | 0.9296 | 0.9296 | 0.816 | 0.816 | 0.8482 | 0.8482 | +0.0000 |
| cross_lingual | 111 | 0.1532 | 0.1532 | 0.1068 | 0.1068 | 0.1242 | 0.1242 | +0.0000 |
| dialect | 37 | 0.6486 | 0.6486 | 0.5392 | 0.5392 | 0.5668 | 0.5668 | +0.0000 |
| en | 21 | 1 | 1 | 0.8929 | 0.8929 | 0.9202 | 0.9202 | +0.0000 |
| mixed | 14 | 1 | 1 | 0.9107 | 0.9107 | 0.933 | 0.933 | +0.0000 |
| xl_ar2en | 22 | 0 | 0 | 0 | 0 | 0 | 0 | +0.0000 |
| xl_en2ar | 89 | 0.191 | 0.191 | 0.1332 | 0.1332 | 0.1549 | 0.1549 | +0.0000 |

## hybrid_rerank (Smart AI / Interactive) per language bucket

| Bucket | n | Recall@5 before | after | MRR@10 before | after | nDCG@10 before | after | Δ nDCG@10 |
|---|---|---|---|---|---|---|---|---|
| ar | 71 | 0.9718 | 0.9859 | 0.8781 | 0.8984 | 0.9052 | 0.9206 | +0.0154 |
| cross_lingual | 111 | 0.8378 | 0.8739 | 0.6542 | 0.789 | 0.7053 | 0.8108 | +0.1055 |
| dialect | 37 | 0.9459 | 0.973 | 0.8063 | 0.8468 | 0.842 | 0.879 | +0.0370 |
| en | 21 | 1 | 1 | 0.9524 | 0.9286 | 0.9649 | 0.9473 | -0.0176 |
| mixed | 14 | 1 | 1 | 1 | 1 | 1 | 1 | +0.0000 |
| xl_ar2en | 22 | 0.8636 | 0.9091 | 0.5595 | 0.7576 | 0.6474 | 0.7965 | +0.1491 |
| xl_en2ar | 89 | 0.8315 | 0.8652 | 0.6776 | 0.7968 | 0.7197 | 0.8144 | +0.0947 |

## Interactive (conversation test turns, hybrid_rerank)

| Query used for retrieval | Profile | n | Recall@5 | MRR@10 | nDCG@10 |
|---|---|---|---|---|---|
| raw | base | 66 | 0.8939 | 0.7293 | 0.7706 |
| raw | finetuned | 66 | 0.8788 | 0.8131 | 0.8339 |
| rewriter | base | 66 | 0.7273 | 0.5924 | 0.6263 |
| rewriter | finetuned | 66 | 0.7576 | 0.6247 | 0.6761 |
| gold | base | 66 | 0.9394 | 0.7715 | 0.8146 |
| gold | finetuned | 66 | 0.9697 | 0.8889 | 0.9098 |

## Out of domain: MIRACL-ar dev (forgetting check)

nDCG@10 0.9001 → 0.8932; Recall@5 0.9236 → 0.9203 (n = 2896).

Paired-bootstrap confidence intervals for the before/after deltas: `results/before_after.md`.

## Full report: before (base)

Source: `results/retrieval_report_base.md`.


Test queries: 254. Models: {"embedder": "BAAI/bge-m3@main", "reranker": "BAAI/bge-reranker-v2-m3"}

| Mode | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR@10 | nDCG@10 | Hit@5 | ms/query |
|---|---|---|---|---|---|---|---|---|
| bm25 | 0.4173 | 0.5591 | 0.5748 | 0.5827 | 0.4773 | 0.5014 | 0.5591 | 0.4 |
| dense | 0.6496 | 0.9252 | 0.9606 | 0.9724 | 0.7739 | 0.8204 | 0.9252 | 26.1 |
| hybrid | 0.4528 | 0.6142 | 0.7598 | 0.9252 | 0.5333 | 0.5858 | 0.6142 | 5.2 |
| hybrid_rerank | 0.6772 | 0.9134 | 0.9252 | 0.9252 | 0.7827 | 0.8188 | 0.9134 | 123.1 |

### bm25: per bucket

| Bucket | n | Recall@5 | MRR@10 | nDCG@10 (95% CI) |
|---|---|---|---|---|
| ar | 71 | 0.9296 | 0.816 | 0.8482 [0.7802, 0.9075] |
| cross_lingual | 111 | 0.1532 | 0.1068 | 0.1242 [0.0728, 0.1781] |
| dialect | 37 | 0.6486 | 0.5392 | 0.5668 [0.4374, 0.7103] |
| en | 21 | 1.0 | 0.8929 | 0.9202 [0.8403, 0.9824] |
| mixed | 14 | 1.0 | 0.9107 | 0.933 [0.8253, 1.0] |
| xl_ar2en | 22 | 0.0 | 0.0 | 0.0 [0.0, 0.0] |
| xl_en2ar | 89 | 0.191 | 0.1332 | 0.1549 [0.0979, 0.2283] |

| Slice | n | Recall@5 | nDCG@10 |
|---|---|---|---|
| confuser | 195 | 0.5538 | 0.5023 |
| long | 11 | 0.0909 | 0.086 |
| negation | 4 | 0.75 | 0.75 |
| numeric | 158 | 0.538 | 0.49 |

### dense: per bucket

| Bucket | n | Recall@5 | MRR@10 | nDCG@10 (95% CI) |
|---|---|---|---|---|
| ar | 71 | 0.9155 | 0.8254 | 0.8552 [0.7873, 0.9136] |
| cross_lingual | 111 | 0.8829 | 0.6661 | 0.7353 [0.6819, 0.7922] |
| dialect | 37 | 1.0 | 0.8117 | 0.8593 [0.7897, 0.9236] |
| en | 21 | 1.0 | 0.9762 | 0.9824 [0.9473, 1.0] |
| mixed | 14 | 1.0 | 0.9643 | 0.9736 [0.9209, 1.0] |
| xl_ar2en | 22 | 0.8636 | 0.7622 | 0.8082 [0.6878, 0.921] |
| xl_en2ar | 89 | 0.8876 | 0.6424 | 0.7173 [0.6586, 0.7799] |

| Slice | n | Recall@5 | nDCG@10 |
|---|---|---|---|
| confuser | 195 | 0.9179 | 0.8104 |
| long | 11 | 0.9091 | 0.7045 |
| negation | 4 | 1.0 | 1.0 |
| numeric | 158 | 0.9114 | 0.8172 |

### hybrid: per bucket

| Bucket | n | Recall@5 | MRR@10 | nDCG@10 (95% CI) |
|---|---|---|---|---|
| ar | 71 | 0.9296 | 0.8556 | 0.8837 [0.8257, 0.9331] |
| cross_lingual | 111 | 0.2523 | 0.1715 | 0.245 [0.1864, 0.3018] |
| dialect | 37 | 0.7297 | 0.6308 | 0.6979 [0.5861, 0.8062] |
| en | 21 | 1.0 | 0.9048 | 0.9297 [0.8594, 0.9824] |
| mixed | 14 | 1.0 | 0.9524 | 0.9643 [0.8929, 1.0] |
| xl_ar2en | 22 | 0.0455 | 0.0517 | 0.1204 [0.0546, 0.1965] |
| xl_en2ar | 89 | 0.3034 | 0.2011 | 0.2758 [0.2152, 0.3458] |

| Slice | n | Recall@5 | nDCG@10 |
|---|---|---|---|
| confuser | 195 | 0.6 | 0.5761 |
| long | 11 | 0.1818 | 0.0965 |
| negation | 4 | 0.75 | 0.75 |
| numeric | 158 | 0.5949 | 0.5716 |

### hybrid_rerank: per bucket

| Bucket | n | Recall@5 | MRR@10 | nDCG@10 (95% CI) |
|---|---|---|---|---|
| ar | 71 | 0.9718 | 0.8781 | 0.9052 [0.8525, 0.9479] |
| cross_lingual | 111 | 0.8378 | 0.6542 | 0.7053 [0.6344, 0.7722] |
| dialect | 37 | 0.9459 | 0.8063 | 0.842 [0.7416, 0.9266] |
| en | 21 | 1.0 | 0.9524 | 0.9649 [0.9121, 1.0] |
| mixed | 14 | 1.0 | 1.0 | 1.0 [1.0, 1.0] |
| xl_ar2en | 22 | 0.8636 | 0.5595 | 0.6474 [0.5235, 0.7868] |
| xl_en2ar | 89 | 0.8315 | 0.6776 | 0.7197 [0.6445, 0.7966] |

| Slice | n | Recall@5 | nDCG@10 |
|---|---|---|---|
| confuser | 195 | 0.9231 | 0.8175 |
| long | 11 | 0.6364 | 0.4903 |
| negation | 4 | 1.0 | 1.0 |
| numeric | 158 | 0.9241 | 0.8194 |

### Interactive (conversation test turns, hybrid_rerank)

| Variant | n | Recall@5 | MRR@10 | nDCG@10 |
|---|---|---|---|---|
| raw | 66 | 0.8939 | 0.7293 | 0.7706 |
| rewriter | 66 | 0.7273 | 0.5924 | 0.6263 |
| gold | 66 | 0.9394 | 0.7715 | 0.8146 |

Out-of-domain MIRACL-ar dev (dense, rerank-style): nDCG@10 0.9001, Recall@5 0.9236


## Full report: after (finetuned)

Source: `results/retrieval_report_finetuned.md`.


Test queries: 254. Models: {"embedder": "/kaggle/working/hams-rag/models/hams-bge-m3-ft/final@main", "reranker": "/kaggle/working/hams-rag/models/hams-reranker-ft/final"}

| Mode | Recall@1 | Recall@5 | Recall@10 | Recall@20 | MRR@10 | nDCG@10 | Hit@5 | ms/query |
|---|---|---|---|---|---|---|---|---|
| bm25 | 0.4173 | 0.5591 | 0.5748 | 0.5827 | 0.4773 | 0.5014 | 0.5591 | 0.5 |
| dense | 0.6575 | 0.937 | 0.9488 | 0.9646 | 0.7799 | 0.8227 | 0.937 | 25.8 |
| hybrid | 0.4488 | 0.6142 | 0.7598 | 0.937 | 0.5318 | 0.5847 | 0.6142 | 5.0 |
| hybrid_rerank | 0.7835 | 0.937 | 0.937 | 0.937 | 0.8512 | 0.8732 | 0.937 | 119.3 |

### bm25: per bucket

| Bucket | n | Recall@5 | MRR@10 | nDCG@10 (95% CI) |
|---|---|---|---|---|
| ar | 71 | 0.9296 | 0.816 | 0.8482 [0.7802, 0.9075] |
| cross_lingual | 111 | 0.1532 | 0.1068 | 0.1242 [0.0728, 0.1781] |
| dialect | 37 | 0.6486 | 0.5392 | 0.5668 [0.4374, 0.7103] |
| en | 21 | 1.0 | 0.8929 | 0.9202 [0.8403, 0.9824] |
| mixed | 14 | 1.0 | 0.9107 | 0.933 [0.8253, 1.0] |
| xl_ar2en | 22 | 0.0 | 0.0 | 0.0 [0.0, 0.0] |
| xl_en2ar | 89 | 0.191 | 0.1332 | 0.1549 [0.0979, 0.2283] |

| Slice | n | Recall@5 | nDCG@10 |
|---|---|---|---|
| confuser | 195 | 0.5538 | 0.5023 |
| long | 11 | 0.0909 | 0.086 |
| negation | 4 | 0.75 | 0.75 |
| numeric | 158 | 0.538 | 0.49 |

### dense: per bucket

| Bucket | n | Recall@5 | MRR@10 | nDCG@10 (95% CI) |
|---|---|---|---|---|
| ar | 71 | 0.9155 | 0.8122 | 0.8422 [0.7755, 0.9021] |
| cross_lingual | 111 | 0.9189 | 0.6909 | 0.7529 [0.6969, 0.8075] |
| dialect | 37 | 0.973 | 0.7905 | 0.8372 [0.7589, 0.9096] |
| en | 21 | 1.0 | 0.9762 | 0.9824 [0.9473, 1.0] |
| mixed | 14 | 1.0 | 1.0 | 1.0 [1.0, 1.0] |
| xl_ar2en | 22 | 0.9091 | 0.7451 | 0.7966 [0.6814, 0.9087] |
| xl_en2ar | 89 | 0.9213 | 0.6774 | 0.742 [0.6799, 0.8049] |

| Slice | n | Recall@5 | nDCG@10 |
|---|---|---|---|
| confuser | 195 | 0.9333 | 0.8098 |
| long | 11 | 1.0 | 0.7413 |
| negation | 4 | 1.0 | 1.0 |
| numeric | 158 | 0.9241 | 0.8065 |

### hybrid: per bucket

| Bucket | n | Recall@5 | MRR@10 | nDCG@10 (95% CI) |
|---|---|---|---|---|
| ar | 71 | 0.9296 | 0.8459 | 0.8762 [0.8168, 0.9292] |
| cross_lingual | 111 | 0.2523 | 0.1723 | 0.2457 [0.1881, 0.3017] |
| dialect | 37 | 0.7297 | 0.6188 | 0.6891 [0.5822, 0.7947] |
| en | 21 | 1.0 | 0.9048 | 0.9297 [0.8594, 0.9824] |
| mixed | 14 | 1.0 | 1.0 | 1.0 [1.0, 1.0] |
| xl_ar2en | 22 | 0.0455 | 0.0549 | 0.132 [0.0628, 0.1993] |
| xl_en2ar | 89 | 0.3034 | 0.2014 | 0.2738 [0.2126, 0.3463] |

| Slice | n | Recall@5 | nDCG@10 |
|---|---|---|---|
| confuser | 195 | 0.6 | 0.5743 |
| long | 11 | 0.1818 | 0.0965 |
| negation | 4 | 0.75 | 0.75 |
| numeric | 158 | 0.5949 | 0.5649 |

### hybrid_rerank: per bucket

| Bucket | n | Recall@5 | MRR@10 | nDCG@10 (95% CI) |
|---|---|---|---|---|
| ar | 71 | 0.9859 | 0.8984 | 0.9206 [0.8719, 0.9618] |
| cross_lingual | 111 | 0.8739 | 0.789 | 0.8108 [0.7433, 0.8753] |
| dialect | 37 | 0.973 | 0.8468 | 0.879 [0.795, 0.9495] |
| en | 21 | 1.0 | 0.9286 | 0.9473 [0.8946, 1.0] |
| mixed | 14 | 1.0 | 1.0 | 1.0 [1.0, 1.0] |
| xl_ar2en | 22 | 0.9091 | 0.7576 | 0.7965 [0.671, 0.921] |
| xl_en2ar | 89 | 0.8652 | 0.7968 | 0.8144 [0.7392, 0.88] |

| Slice | n | Recall@5 | nDCG@10 |
|---|---|---|---|
| confuser | 195 | 0.9487 | 0.8898 |
| long | 11 | 0.7273 | 0.6937 |
| negation | 4 | 1.0 | 1.0 |
| numeric | 158 | 0.943 | 0.8773 |

### Interactive (conversation test turns, hybrid_rerank)

| Variant | n | Recall@5 | MRR@10 | nDCG@10 |
|---|---|---|---|---|
| raw | 66 | 0.8788 | 0.8131 | 0.8339 |
| rewriter | 66 | 0.7576 | 0.6247 | 0.6761 |
| gold | 66 | 0.9697 | 0.8889 | 0.9098 |

Out-of-domain MIRACL-ar dev (dense, rerank-style): nDCG@10 0.8932, Recall@5 0.9203

