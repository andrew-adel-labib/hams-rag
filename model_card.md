# Model cards

One section per fine-tuned model, filled from the training logs in `results/train_logs/` and the benchmark
results in `results/`. `scripts/publish_model_cards.py` publishes each section as the card of its Hugging Face
repo, with license, base-model and task metadata. All four were trained on a free Kaggle T4 (preset `t4` in
`configs/training_config.yaml`, FP16, no BF16 on Turing) and evaluated on the held-out test split of the
Hams KB-RAG dataset ([`DATASHEET.md`](DATASHEET.md)), which no model saw during training.

| Model | Hugging Face | Base | Method | Train time (T4) |
|---|---|---|---|---|
| Embedder | [AndrOidBB7/hams-bge-m3-ft](https://huggingface.co/AndrOidBB7/hams-bge-m3-ft) | BAAI/bge-m3 | full fine-tuning, word embeddings frozen | 58.7 min (2× T4) |
| Reranker | [AndrOidBB7/hams-reranker-ft](https://huggingface.co/AndrOidBB7/hams-reranker-ft) | BAAI/bge-reranker-v2-m3 | full fine-tuning | 8.9 min |
| Generator adapter | [AndrOidBB7/hams-qwen3-rag-lora](https://huggingface.co/AndrOidBB7/hams-qwen3-rag-lora) | Qwen/Qwen3-4B | QLoRA (NF4) | 95.9 min |
| Rewriter adapter | [AndrOidBB7/hams-rewriter-lora](https://huggingface.co/AndrOidBB7/hams-rewriter-lora) | Qwen/Qwen3-1.7B | LoRA (FP16 base) | 2.9 min |

---

## 1. hams-bge-m3-ft (embedding model)

| Field | Value |
|---|---|
| Base model | [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) (XLM-RoBERTa-large, 568M params, 1024-dim CLS) |
| License | MIT (inherited); commercial use allowed |
| Intended use | Dense retrieval over Arabic/English enterprise knowledge, including cross-lingual and code-switched queries |
| Out of scope | Languages other than Arabic/English; non-retrieval tasks; documents far from customer-support style |
| Method | Full fine-tuning of the 24 transformer layers; word-embedding matrix frozen (311.8M trainable parameters) |
| Loss | CachedMultipleNegativesRankingLoss (InfoNCE, scale 20, mini-batch 16) inside MatryoshkaLoss (1024/512/256) |
| Hard negatives | Designed confusers + BM25 negatives + base-model mining (ranks 5–50, relative margin 0.05, 3 per query); a chunk sharing a fact with a positive is never a negative |
| Batching | Fact-aware sampler: no two queries about the same fact in one batch |
| Data | 1,157 Hams KB training rows (train split + augmentations) + 2,665 MIRACL-ar training rows (Apache-2.0) |
| Hyperparameters | 3 epochs, batch 64, LR 2e-5, warmup 0.1, weight decay 0.01, linear decay, FP16, max length 384 (queries 64), validation every 10 steps, early stopping patience 3 on validation macro nDCG@10, seed 42 |
| Hardware / time | 2× Tesla T4 16 GB, 58.7 min |
| Serving | FP16, CLS pooling, normalized, 1024 dimensions; Qdrant HNSW with INT8 scalar quantization |
| Size | 568M params: 1.1 GB in FP16; ≈1.1 GB of VRAM for the weights; runs on CPU (slowly) and GPU |

**Results (test split).**

| | Base | Fine-tuned |
|---|---|---|
| Dense only, nDCG@10 (254 queries) | 0.820 | 0.823 |
| Dense only, Recall@5 | 0.925 | 0.937 |
| Trainer evaluator, macro nDCG@10 over buckets (1024 / 512 / 256 dims) | 0.866 | 0.867 / 0.869 / 0.847 |
| MIRACL-ar dev, nDCG@10 (out of domain, forgetting check) | 0.900 | 0.893 |

Fine-tuning did not measurably change the embedder (the T4 run is about 60 optimizer steps). The retrieval
gain of the system comes from the reranker (below). Matryoshka training keeps 512 dimensions at the quality of
1024 (0.869 vs 0.867), which is available as a latency/memory option.

**Limitations.** Trained on a synthetic single-company corpus; dialect coverage is limited to Saudi queries in
the dataset; long documents must be chunked (384 tokens used in training).

---

## 2. hams-reranker-ft (cross-encoder)

| Field | Value |
|---|---|
| Base model | [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) (568M params) |
| License | Apache-2.0; commercial use allowed |
| Method | Full fine-tuning, sentence-transformers CrossEncoderTrainer |
| Loss | BinaryCrossEntropyLoss with pos_weight = 7 (number of negatives per positive) |
| Negatives | Top-30 hybrid candidates from the **fine-tuned** embedder + BM25, designed confusers first, fact-id exclusion; 7 per positive |
| Data | 8,960 query–passage pairs from the training split |
| Hyperparameters | 2 epochs, batch 8, LR 1e-5, warmup 0.1, weight decay 0.01, max length 384, FP16, seed 42 |
| Hardware / time | 1× Tesla T4, 8.9 min; validation after training: nDCG@10 0.862, MRR@10 0.814 |
| Calibration | Platt scaling on validation: a = 0.667, b = −2.275; ECE 0.072 raw → 0.010 calibrated |
| Abstention | Threshold τ = 0.019 on the calibrated score (validation not-found F1 0.78, false abstention 0.8%) |
| Size | 568M params: 1.1 GB in FP16; ≈1.1 GB VRAM plus activations for 20 pairs × 384 tokens |

**Results (test split, hybrid + rerank, the served configuration).**

| | Base reranker | Fine-tuned |
|---|---|---|
| nDCG@10, all queries | 0.819 | 0.873 |
| nDCG@10, cross-lingual (95% CI of Δ [0.070, 0.144], p = 0.0005) | 0.705 | 0.811 |
| Recall@1 / Recall@5 | 0.677 / 0.913 | 0.784 / 0.937 |

**Limitations.** 512-token window (384 used in training); scores are calibrated on this domain only.

---

## 3. hams-qwen3-rag-lora (generator adapter)

| Field | Value |
|---|---|
| Base model | [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B), non-thinking mode |
| License | Apache-2.0; commercial use allowed |
| Method | QLoRA (NF4 base, double quantization), r = 16, α = 32, dropout 0.05, on q/k/v/o/gate/up/down projections (33M adapter parameters) |
| Objective | Completion-only cross-entropy on grounded answers with `[n]` citations, or the exact sentinel `NOT_FOUND` |
| Data | 804 RAFT-style training examples built from the real fine-tuned retrieval with the serving prompt: answerable, confuser, unanswerable and explicit language-request cases |
| Hyperparameters | 2 epochs, batch 1 × gradient accumulation 16, LR 2e-4 cosine, warmup 0.03, max length 3,072, paged AdamW 8-bit, seed 42 |
| Hardware / time | 1× Tesla T4, 95.9 min; final validation loss 0.506 |
| Serving (benchmarks) | Merged into FP16 Qwen3-4B (`scripts/merge_lora.py`) and served by vLLM 0.9.2 on a T4; the L4 path loads the adapter at runtime on Qwen3-4B-AWQ |
| Size | adapter 33M params; merged model 8 GB in FP16 |

**Results (test split, Smart AI Search, same retrieval and prompt for both).**

| | Base Qwen3-4B | With adapter |
|---|---|---|
| Faithfulness (judge) | 0.912 | 0.915 |
| Hallucination rate, answerable questions | 0.184 | 0.152 |
| Answer relevance (judge) | 0.875 | 0.766 |
| Citation precision / recall | 0.857 / 0.834 | 0.740 / 0.736 |
| Not-found F1 / false-abstain rate | 0.571 / 5.9% | 0.419 / 9.5% |
| Language correctness | 0.996 | 1.000 |
| chrF / ROUGE-L against references | 36.7 / 0.355 | 47.6 / 0.482 |

**Ablation** (`results/ablation.md`, same fine-tuned retrieval with and without this adapter): without it,
answer relevance is 0.887 instead of 0.766, citation precision/recall 0.835/0.827 instead of 0.740/0.736 and
false abstentions 3.2% instead of 9.5% (p ≤ 0.003 each), with the same faithfulness (0.916 vs 0.915). The
adapter's only significant gain is closeness to the reference style (chrF +12.9). It is therefore **not part of
the recommended configuration** (`ft_retrieval`) until retrained.

**Limitations.** The adapter learned the short, single-citation style of its training targets and abstains
more often than the base model (`results/error_analysis.md`, R1–R2). Answers are capped at 160 tokens.

---

## 4. hams-rewriter-lora (query rewriter adapter)

| Field | Value |
|---|---|
| Base model | [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) |
| License | Apache-2.0; commercial use allowed |
| Method | LoRA r = 16, α = 32, dropout 0.05, on q/k/v/o/gate/up/down projections (17M adapter parameters), FP16 base |
| Data | 191 examples: multi-turn traces (history of up to 3 turns + follow-up → gold standalone query) and 30% identity examples |
| Hyperparameters | 3 epochs, batch 4 × gradient accumulation 4, LR 2e-4 cosine, warmup 0.03, max length 1,024, seed 42 |
| Hardware / time | 1× Tesla T4, 2.9 min; final validation loss 0.551 |
| Serving (benchmarks) | Merged into FP16 Qwen3-1.7B, separate vLLM instance (0.40 of GPU 1), at most 48 output tokens, rewrite cache |

**Results (test conversations, 66 turns, 36 follow-ups).** See `results/generation_report.md` (Query rewriting)
and `results/retrieval_report.md` (Interactive). Retrieval with the rewritten follow-up reaches nDCG@10 0.676,
against 0.834 with the raw follow-up and 0.910 with the gold rewrite (fine-tuned profile); the rewriter
sometimes switches language or picks the wrong antecedent (`results/error_analysis.md`, R3). Rewrite p95 is
0.29 s in process on a T4, against a 0.2 s target.

**Limitations.** Short outputs only; history limited to 3 turns.
