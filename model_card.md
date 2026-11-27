# Model cards

One section per fine-tuned model. The same text is published on each Hugging Face page. Every
"Results" table is filled from `results/` after the L4 runs; fields marked _fill_ must not be
left empty at submission.

---

## 1. hams-bge-m3-ft (embedding model)

| Field | Value |
|---|---|
| Base model | [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) (XLM-RoBERTa-large, 568M params, 1024-dim CLS) |
| License | MIT (inherited); commercial use allowed |
| Intended use | Dense retrieval over Arabic/English enterprise knowledge, including cross-lingual and code-switched queries |
| Out of scope | Languages other than Arabic/English; non-retrieval tasks; documents far from customer-support style |
| Method | Full fine-tuning of the 24 transformer layers; word-embedding matrix frozen |
| Loss | CachedMultipleNegativesRankingLoss (scale 20) inside MatryoshkaLoss (1024/512/256) |
| Hard negatives | Designed confusers + BM25 negatives + base-model mining (ranks 5–50, relative margin 0.05), fact-id exclusion |
| Batching | Fact-aware sampler (no shared fact/positive in a batch) |
| Data | Hams KB train split (synthetic, document-level split) + augmentations ≤30% + MIRACL ar/en (Apache-2.0) |
| Hyperparameters | epochs 2, batch 128, LR 1e-5, warmup 0.1, weight decay 0.01, linear, BF16, max length 512 (query 64), seed 42 |
| Hardware / time | _fill from results/train_logs/embedder_*.json_ |
| Serving | Text-Embeddings-Inference FP16, CLS pooling, normalized; Qdrant INT8 scalar quantization; dim _fill (O6)_ |
| Size | disk ≈1.1 GB (FP16 safetensors), VRAM ≈1.5 GB with activations; runs on CPU (slow) and GPU |

**Results (test set, hybrid_rerank and dense; before → after)** — _paste from `results/before_after.md`
and `results/retrieval_report_*.md`, including MIRACL-ar dev (forgetting check)._

**Limitations.** Trained on a synthetic single-company corpus; dialect coverage is limited to Saudi
queries in the dataset; long documents must be chunked (≤512 tokens used in training).

---

## 2. hams-reranker-ft (cross-encoder)

| Field | Value |
|---|---|
| Base model | [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) (568M) |
| License | Apache-2.0; commercial use allowed |
| Method | Full fine-tuning, sentence-transformers CrossEncoderTrainer |
| Loss | BinaryCrossEntropyLoss, pos_weight = 7 (ablations: LambdaLoss, MNRL) |
| Negatives | Hybrid candidates from the **fine-tuned** embedder + BM25, designed confusers first, fact-id exclusion |
| Hyperparameters | epochs 2, 16 queries × 8 passages per step, LR 1e-5, warmup 0.1, weight decay 0.01, max length 512 |
| Calibration | Platt scaling on validation (a, b in `configs/calibration_finetuned.yaml`); ECE before/after _fill_ |
| Abstention | τ chosen for max not-found F1 with ≤5% false abstention; _fill τ and F1_ |
| Size | disk ≈1.1 GB FP16, VRAM ≈2 GB at 20 pairs × 512 tokens |

**Results** — _rerank ablations R7 vs R8 vs R9; validation nDCG@10 before/after from train logs._

**Limitations.** 512-token window; scores are calibrated on this domain only.

---

## 3. hams-qwen3-rag-lora (generator adapter)

| Field | Value |
|---|---|
| Base model | [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B), non-thinking mode |
| License | Apache-2.0; commercial use allowed |
| Method | QLoRA (NF4 base, double quant), r=16, α=32, dropout 0.05, q/k/v/o/gate/up/down projections |
| Objective | Completion-only cross-entropy on grounded answers with `[n]` citations or the exact sentinel `NOT_FOUND` |
| Data | RAFT-style examples from the real fine-tuned retrieval with the serving prompt: answerable, confuser, unanswerable, language-request |
| Hyperparameters | epochs 2, effective batch 16, LR 2e-4 cosine, warmup 0.03, max length 4096, paged AdamW 8-bit |
| Serving | vLLM `--enable-lora` on Qwen3-4B-AWQ (or merged + AWQ via `scripts/quantize_awq.py`) |
| Size | adapter ≈ _fill_ MB; base AWQ ≈5.7 GB |

**Results** — faithfulness, hallucination rates, not-found F1, language correctness before/after (same prompt and contexts).

**Limitations.** Answers capped at ~120 tokens by design; fluency in dialect is not targeted.

---

## 4. hams-rewriter-lora (query rewriter adapter)

| Field | Value |
|---|---|
| Base model | [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) |
| License | Apache-2.0; commercial use allowed |
| Method | LoRA r=16, α=32, BF16; 3 epochs, LR 2e-4 cosine |
| Data | Multi-turn traces (history ≤3 turns + follow-up → gold standalone query) + 30% identity examples |
| Selection | Retrieval Recall@5 with the rewritten query (vs gold-rewrite upper bound) |
| Serving | separate vLLM instance (0.12 GPU), max 48 output tokens, prefix caching, rewrite cache |

**Results** — rewrite chrF, judged equivalence, conversation Recall@5 (raw / rewriter / gold), rewrite p95 latency.
