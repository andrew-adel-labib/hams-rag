# Hams RAG — Self-hosted Arabic & English RAG for an enterprise knowledge bank

A fully self-hosted, open-source retrieval-augmented generation system over a bilingual
(Arabic / English) knowledge bank, with three search modes behind one API:

| Mode | What it does | Models involved |
|---|---|---|
| **Quick Search** | BM25 keyword search with Arabic/English analysis; ranked snippets with page and score | none (CPU only) |
| **Smart AI Search** | Grounded answer with citations; "not found" instead of guessing | fine-tuned BGE-M3 + fine-tuned reranker + Qwen3 (LoRA) |
| **Interactive AI Search** | Multi-turn chat with session memory, query rewriting, follow-ups, language switching | same + fine-tuned Qwen3-1.7B rewriter |

Fine-tuned models: `AndrOidBB7/hams-bge-m3-ft`, `AndrOidBB7/hams-reranker-ft`, `AndrOidBB7/hams-qwen3-rag-lora`,
`AndrOidBB7/hams-rewriter-lora` (links added after training). Demo video: _link_.

---

## Contents
1. [Language scope](#1-language-scope) · 2. [Architecture](#2-architecture) · 3. [Why this architecture](#3-why-this-architecture-for-arabic--english) ·
4. [Models and licenses](#4-models-licenses-and-commercial-use) · 5. [Dataset](#5-dataset) · 6. [Fine-tuning](#6-fine-tuning) ·
7. [Reproduce end to end](#7-reproduce-end-to-end) · 8. [Ingestion](#8-ingesting-new-documents) · 9. [Inference](#9-inference-for-each-mode) ·
10. [Demo](#10-demo) · 11. [Benchmarking](#11-benchmarking) · 12. [Results](#12-results) · 13. [Latency and concurrency](#13-latency-and-concurrency) ·
14. [Known limitations](#14-known-limitations) · 15. [Possible improvements](#15-possible-improvements) · 16. [Repository layout](#16-repository-layout)

---

## 1. Language scope

| Bucket | Supported | Evaluation label |
|---|---|---|
| Modern Standard Arabic | yes | `ar` |
| English | yes | `en` |
| Mixed Arabic/English documents and queries (code-switching) | yes | `mixed` |
| Arabic query → English document | yes | `xl_ar2en` |
| English query → Arabic document | yes | `xl_en2ar` |
| Western (0–9) and Eastern Arabic (٠–٩) numerals, interchangeably | yes | `numeric` slice |
| Saudi dialect queries (bonus) | best effort | `dialect` |
| Other dialects / languages, OCR of scanned PDFs | no | — |

The dataset, fine-tuning, demo and every benchmark table use exactly these labels.

## 2. Architecture

```
                         ┌──────────── FastAPI  POST /v1/search {mode, query, session_id, stream} ────────────┐
query ─► normalize ─► detect language ─┬─► quick_search : Tantivy BM25 ─► snippets ───────────────────────────► JSON
         (2 strengths)                 │
                                       ├─► smart_ai     : BM25 ∥ dense (Qdrant) ─► RRF ─► reranker ─► gate τ
                                       │                   └─► vLLM Qwen3 + LoRA (SSE) ─► citations + grounding checks
                                       └─► interactive  : Valkey session ─► rewrite gate ─► rewriter (vLLM 1.7B)
                                                           └─► smart_ai backbone ─► follow-ups (precomputed)

ingestion: PDF/DOCX/HTML/MD/TXT ─► loaders (structure, pages) ─► section-aware chunker
           ─► SQLite chunk store (source of truth) ─► Tantivy (BM25) + Qdrant (dense)
```

| Container | Role | Device |
|---|---|---|
| `api` | FastAPI, Tantivy, chunk store, web UI | CPU |
| `qdrant` | vector index (HNSW, INT8 scalar quantization) | CPU |
| `valkey` | session memory | CPU |
| `tei-embed` / `tei-rerank` | Text-Embeddings-Inference, FP16, dynamic batching | GPU |
| `vllm-gen` | generator, AWQ INT4, prefix caching, chunked prefill, LoRA | GPU (0.50 of 24 GB) |
| `vllm-rewrite` | rewriter (1.7B + LoRA) | GPU (0.12 of 24 GB) |

Planned GPU budget on one L4: about 20 GB of 24 GB. The measured peak is in `results/concurrency_report.md`.

## 3. Why this architecture for Arabic + English

- **Two normalization strengths.** BM25 needs aggressive folding (أ/إ/آ→ا, ى→ي, ة→ه, digits, separators,
  tashkeel, tatweel). Neural encoders were pre-trained on real orthography, so they only get noise removal and
  digit unification. Folding before embedding would push inputs away from the training distribution.
- **Light10 Arabic stemming, not Snowball.** Measured on this vocabulary, Snowball is inconsistent: «الضمان»→«الضم»
  but «ضمان»→«ضمان». Light10 (Larkey et al.) is the standard light stemmer for Arabic IR.
- **Hybrid retrieval.** BM25 nails exact codes, prices and names (`HMS-MT-500`, «٤٬٥٠٠»). Dense retrieval handles
  paraphrase, dialect and cross-lingual queries, where BM25 scores near zero (see `results/retrieval_report_*.md`).
- **One XLM-R vocabulary for embedder and reranker** (BGE-M3 and bge-reranker-v2-m3), so Arabic tokenizes
  identically at both stages.
- **Three layers against hallucination:** a calibrated reranker gate, a trained `NOT_FOUND` sentinel, and
  deterministic post-checks (valid citations, numbers present in the cited sources, language drift).

## 4. Models, licenses and commercial use

Verify each license on the model card on submission day; sizes marked ≈ are planning estimates replaced
by measured values in `LICENSES.md`.

| Component | Hugging Face | License | Commercial | Disk | VRAM | CPU | GPU | Quantization | Known limitations |
|---|---|---|---|---|---|---|---|---|---|
| Embedder (fine-tuned) | [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) | MIT | yes | ≈1.1 GB FP16 | ≈1.5 GB | yes (slow) | yes | FP16; INT8 vectors | dense head only used |
| Reranker (fine-tuned) | [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | Apache-2.0 | yes | ≈1.1 GB FP16 | ≈2 GB | yes (slow) | yes | FP16 | 512-token window |
| Generator + LoRA | [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) (served as [Qwen3-4B-AWQ](https://huggingface.co/Qwen/Qwen3-4B-AWQ)) | Apache-2.0 | yes | ≈2.7 GB | ≈12 GB reserved incl. KV | GGUF/llama.cpp | yes | AWQ INT4 / FP8 | weaker in dialect than MSA |
| Rewriter + LoRA | [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | Apache-2.0 | yes | ≈3.4 GB | ≈2.9 GB | yes | yes | BF16 | short outputs only |
| Teacher (data only) | Qwen3-32B-AWQ / 14B-AWQ | Apache-2.0 | yes | — | — | — | yes | AWQ | not part of serving |
| Judge (eval only) | Mistral-Small-3.x-24B | Apache-2.0 | yes | — | — | — | yes | AWQ | validated against humans |
| Qdrant, Tantivy, vLLM, TEI, Valkey, FastAPI | — | Apache-2.0 / MIT / BSD-3 | yes | — | — | — | — | — | see `LICENSES.md` |

## 5. Dataset

Built by `scripts/prepare_data.py` from a curated **world bible** (`data/bible/company.yaml`): structured
bilingual facts about a fictional Saudi furniture retailer, with confuser groups (Premium vs Standard SLA,
Riyadh vs Jeddah delivery, bedroom vs sofa warranty…). Full documentation is in [`DATASHEET.md`](DATASHEET.md).

- **Corpus:** pure Arabic, pure English and mixed documents in Markdown, DOCX and HTML. Some Arabic documents use
  Eastern digits. All contain dates, prices, names, locations and product codes.
- **Retrieval pairs:** query → positive chunk ids (derived from fact ids, so every chunk holding the fact is
  a positive), with designed confusers and BM25 hard negatives. Buckets: `ar`, `en`, `mixed`, `dialect`,
  `xl_ar2en`, `xl_en2ar`. Slices: `numeric`, `long`, `confuser`, `negation`.
- **QA pairs:** question → reference answer with about 15% unanswerable questions (`NOT_FOUND`).
- **Multi-turn traces:** follow-ups (ellipsis, pronouns, "what about…"), gold rewrites, ≥30% with a language switch.
- **Splits:** by **document**, 70/10/20, stratified by language, frozen with SHA-256 hashes in `data/splits/manifest.json`.
- **Generation modes:** `--llm none` (deterministic template data, used by CI) or `--llm openai` (open teacher
  model expands the bible, writes prose, generates and judges queries, back-translates).
- **Public data:** MIRACL Arabic/English (Apache-2.0) as a training regularizer and an out-of-domain check.
- **License:** synthetic data and code under the project license (see `LICENSES.md`); MIRACL under Apache-2.0.

The `data/` folder shipped in the repository is the **template-mode** dataset (seconds to regenerate, used by
tests and smoke runs). The full teacher-generated dataset is published to the private HF dataset repo
`AndrOidBB7/hams-kb-rag` with its version tag.

## 6. Fine-tuning

All hyperparameters live in [`configs/training_config.yaml`](configs/training_config.yaml), with presets `l4`, `t4` (free GPUs)
and `smoke`. Training logs are written to `results/train_logs/`.

### 6.1 Embedder — BGE-M3 (`scripts/train_embeddings.py`)
| Item | Choice |
|---|---|
| Why | strongest open multilingual retriever for Arabic + cross-lingual; shares vocabulary with the reranker |
| Layers | all 24 transformer layers trained; **word-embedding matrix frozen** (≈45% of params; keeps vocabulary alignment) |
| Method | full fine-tuning (LoRA r=32 run as ablation) |
| Loss | `CachedMultipleNegativesRankingLoss` (InfoNCE, scale 20 = τ 0.05) inside `MatryoshkaLoss` (1024/512/256) |
| Hard negatives | designed confusers + BM25 negatives + base-model mining (ranks 5–50, 5% relative margin), never a chunk sharing a fact with a positive |
| Batching | fact-aware sampler: no two queries about the same fact in one batch (no false in-batch negatives) |
| Data | KB train split + augmentations (≤30%) + MIRACL ar/en |
| Hyperparameters | 2 epochs, batch 128 (64 on T4), LR 1e-5, warmup 0.1, weight decay 0.01, linear decay, BF16 (FP16 on T4) |
| Selection | macro-average validation nDCG@10 over language buckets, early stopping patience 3 |

### 6.2 Reranker — bge-reranker-v2-m3 (`scripts/train_reranker.py`, `scripts/calibrate_reranker.py`)
Candidates are mined with the **fine-tuned** embedder plus BM25, so the reranker trains on its inference
distribution. Loss: BCE with `pos_weight` = number of negatives (7). LambdaLoss and MNRL are ablations. Other
settings: 2 epochs, LR 1e-5, max length 512. After training, Platt calibration is fitted on validation and the
abstention threshold τ is chosen to maximize not-found F1 with at most 5% wrongly abstained answerable questions.

### 6.3 Generator and rewriter LoRA (`scripts/build_sft_data.py`, `scripts/train_lora.py`)
- **Generator:** QLoRA (NF4) on Qwen3-4B (trainable on a free T4; Qwen3-8B is a drop-in option on an L4), r=16, α=32, dropout 0.05, all attention and MLP projections,
  LR 2e-4 cosine, 2 epochs, completion-only loss. Data is RAFT-style, built from the real fine-tuned retrieval with
  the exact serving prompt: answerable, confuser, unanswerable (`NOT_FOUND`) and explicit language-request cases.
- **Rewriter:** LoRA on Qwen3-1.7B from multi-turn traces, plus 30% identity examples. It returns standalone
  queries in the current turn's language.
- **Serving:** adapters are loaded by vLLM (`--enable-lora`); optionally merged and AWQ-quantized with in-domain
  calibration (`scripts/quantize_awq.py`).

### 6.4 Text normalization and augmentation
Normalization is described in §3 (code: `hams_rag/text/normalize.py`). Augmentation (training split only,
≤30%): numeral-script swaps, orthographic noise (hamza/alef/ya variants, diacritics), typos, and teacher
back-translation Arabic↔English.

### 6.5 Latency work after fine-tuning
Matryoshka truncation, INT8 vectors, FP16 TEI with dynamic batching, AWQ/FP8 generator, prefix caching,
the rewrite gate, and precomputed follow-ups. Every attempt, including failures, is in `results/optimization_log.md`.

### 6.6 Free GPUs
`notebooks/free_gpu_finetune.ipynb` runs the whole training side on a free Kaggle/Colab T4. The `t4` preset
uses FP16 with smaller batches; every run pushes checkpoints to the Hub and resumes automatically.
**Benchmarks must be run on the L4.**

## 7. Reproduce end to end

The complete, phase-by-phase procedure (with expected outputs and an acceptance gate per phase) is in
**[`RUNBOOK.md`](RUNBOOK.md)**. Every step runs the same way on Windows, macOS and Linux: the project
has no shell scripts and no Makefile; repeatable steps are tasks in [`tasks.py`](tasks.py) (standard-library
Python), run as `uv run tasks.py <task>`. `uv run tasks.py` with no task lists them all, and `--dry-run`
prints the exact commands a task would execute.

```text
uv sync --frozen                                   # laptop / CI   (GPU machine: uv run tasks.py install)
uv run tasks.py doctor                             # checks tools, GPU, ports, tokens, dataset
uv run tasks.py smoke                              # whole pipeline on CPU with stand-in models (minutes)

uv run tasks.py data-llm public                    # dataset (teacher LLM served on :8000) + MIRACL
uv run tasks.py evaluate --profile base            # BEFORE: start stack, index, calibrate, benchmark
uv run tasks.py train sft lora --preset l4         # fine-tuning (or the free-GPU notebook, preset t4)
uv run tasks.py pull-models --hf-user NAME
uv run tasks.py down evaluate --profile finetuned  # AFTER: same stack with the fine-tuned models
uv run tasks.py judge                              # LLM-judge metrics for both profiles (stack stopped)
uv run tasks.py report                             # error analysis + before/after table
```

The expected commands from the assessment work as written, for example
`uv run python scripts/infer.py --mode interactive --session new --query "كم رسوم التركيب؟"`.
Plain `python ...` works the same after activating the environment
(`.venv\Scripts\activate` on Windows, `source .venv/bin/activate` on macOS/Linux).

**Two-pass judging.** The 24B judge does not fit on the L4 next to the serving stack, so
`bench-generation` runs with `--judge none` while the stack is up and saves every answer; `tasks.py judge`
then stops the stack, starts the judge container alone, scores the saved answers with
`scripts/judge_outputs.py` (resumable) and stops it. Metric definitions are shared
(`hams_rag/eval/generation.py`), so the result is identical to a one-pass run.

### Dependency management (uv)
| File | Role |
|---|---|
| `pyproject.toml` | declared dependencies: runtime (exact pins), `ml` extra (bounded ranges), `quant` extra, `dev` group |
| `uv.lock` | the exact resolution for every platform: the source of truth for reproducibility |
| `.python-version` | Python 3.12 (uv downloads it if missing) |
| `requirements.txt`, `requirements/base.txt` | pip mirrors exported from `uv.lock` (`uv run tasks.py requirements`) |
| `requirements/ml.txt` | unpinned ranges for Kaggle/Colab, where torch + CUDA are pre-installed |

Add a dependency with `uv add <pkg>` (or `uv add --optional ml <pkg>`), then `uv run tasks.py requirements`
and commit `pyproject.toml`, `uv.lock` and the exported files together.

## 8. Ingesting new documents

```bash
uv run python scripts/ingest.py --path data/corpus/                 # new or changed files only (SHA-256)
uv run python scripts/ingest.py --path new_policy.pdf --force
uv run python scripts/ingest.py --delete policy_returns_ar
uv run python scripts/ingest.py --api http://localhost:8000 --path new_policy.pdf   # while the stack runs
```
Each file is parsed (with structure and pages), chunked by section, and written to the chunk store, BM25 and
Qdrant in one step; a changed file replaces its old chunks everywhere. While the Docker stack is running,
send documents through the API (`--api`, or the web UI's upload box): the API container owns the index writer.

## 9. Inference for each mode

```bash
uv run python scripts/infer.py --mode quick_search    --query "سياسة الاسترجاع"
uv run python scripts/infer.py --mode smart_ai_search --query "What is the SLA for premium support?"
uv run python scripts/infer.py --mode interactive --session new --query "كم رسوم التركيب؟"
uv run python scripts/infer.py --mode interactive --repl
uv run python scripts/infer.py --api http://localhost:8000 --mode smart_ai_search --stream \
    --query "ما هي مدة الضمان على غرف النوم؟"                     # token-by-token over SSE
```
Responses follow the assessment's payloads, with extra diagnostic fields: `response_language`, `not_found`,
`grounding`, `model`, `rewrite_skipped`. Latency fields are `preprocessing`, `query_rewrite`, `retrieval`,
`time_to_first_result`, `rerank`, `prompt_build`, `time_to_first_token`, `generation_total`, `postprocessing`
and `total`.

## 10. Demo

With the stack running (`uv run tasks.py serve`), open http://localhost:8000: the API container serves the
web UI. The UI lets you pick a mode, ask in Arabic or English
(right-to-left text is handled automatically), and see streamed answers with clickable citations, the rewritten
query, follow-up suggestions, a per-stage latency timeline, and document upload. With no GPU at all,
`uv run tasks.py demo-cpu` runs it on stand-in models. `GET /v1/debug/retrieval?query=…` shows BM25, dense, hybrid and
reranked results side by side, which is used in the video to show base vs fine-tuned retrieval.

## 11. Benchmarking

| Script | Measures | Output |
|---|---|---|
| `benchmark_retrieval.py` | Recall@1/5/10/20, Hit@k, MRR, nDCG@10 (+95% CI) per mode, bucket, slice; BM25 vs dense vs hybrid vs hybrid+rerank; interactive raw/rewriter/gold; MIRACL OOD | `results/retrieval_report_<profile>.md` |
| `benchmark_generation.py` + `judge_outputs.py` | faithfulness, answer relevance, context P/R, ALCE citation P/R, hallucination rates, not-found P/R/F1, number accuracy, BLEU/chrF/ROUGE-L (Arabic-safe), language correctness | `results/generation_report_<profile>.md` |
| `benchmark_latency.py` | per-stage avg/p50/p95/p99/max, TTFT, first result, top-k sweeps, 1k/10k/100k corpus scaling, HTTP end-to-end | `results/latency_report.md` |
| `benchmark_concurrency.py` | 1/2/4/8/16 users per mode + mixed: avg, p95, QPS, TTFT, GPU and host memory, failures, knee | `results/concurrency_report.md` |
| `error_analysis.py` | candidates in all 9 required categories, both profiles | `results/error_analysis.md` |
| `compare_before_after.py` | the before/after table with paired bootstrap Δ, CI, p | `results/before_after.md` |
| `human_eval/make_sheet.py`, `score.py` | 30 blinded items × 2 systems, 5 criteria, inter-rater κ | `results/human_eval.json` |

## 12. Results

All numbers are produced by the scripts above. **Never edit these tables by hand**: paste them from the
generated files after the L4 runs.

- Before vs after fine-tuning: `results/before_after.md`, with a written conclusion stating whether
  fine-tuning improved retrieval, answers, latency, or a combination.
- Retrieval: `results/retrieval_report_base.md`, `results/retrieval_report_finetuned.md`.
- Generation: `results/generation_report_{base,finetuned}.md`, `results/human_eval.json`.
- Error analysis: `results/error_analysis.md`. Optimization log: `results/optimization_log.md`.

## 13. Latency and concurrency

Targets (p95, one L4): Quick Search < 100 ms; Smart AI TTFT < 1.5 s and total < 4 s; rewrite < 200 ms.
Reports: `results/latency_report.md` and `results/concurrency_report.md`, including the hardware fingerprint,
batch and streaming settings, and the longest input tested.

Measured during development, on 1 vCPU with no GPU: Quick Search p95 was **8.1 ms at 100k chunks**, and
4.3 ms end to end over HTTP.

## 14. Known limitations

- **Synthetic data.** The knowledge bank is fictional and generated from one bible; the teacher shares a model
  family with the generator. Mitigations: a hand-verified test subset, an overlap cap, and MIRACL as an
  out-of-domain check.
- **Arabic PDFs** produced in visual order cannot be fully recovered by text extraction. DOCX/HTML are preferred;
  scanned PDFs (no text layer) are rejected because OCR is not included.
- **Light stemming** misses broken plurals (كتاب/كتب) in Quick Search. The dense retriever covers them in AI modes.
- **LLM judge metrics** depend on the judge. Its agreement with humans is reported per language.
- **Single API process**, because Tantivy allows one writer. Reads scale on the thread pool and the event loop.
- **Speculative decoding together with LoRA** depends on the vLLM version; the merged-model path is provided.

## 15. Possible improvements

ColBERT/sparse heads of BGE-M3 as a third retrieval leg; listwise distillation of the reranker from a larger
LLM; OCR (e.g. an open Arabic-capable OCR) for scanned PDFs; Arabic morphological analysis (CAMeL Tools) for
Quick Search; KV-cache offloading for longer conversations; a dialect-specific fine-tuning round; a smaller
distilled generator for CPU-only deployment.

## 16. Repository layout

```
hams_rag/        package: text, ingest, index, search, models, generation, interactive, data, training, eval, api
scripts/         prepare_data, build_index, ingest, infer, train_*, calibrate_reranker, build_sft_data,
                 benchmark_*, judge_outputs, error_analysis, compare_before_after, download_public_data,
                 quantize_awq, hub (pull/push models and dataset)
tasks.py         cross-platform task runner (replaces the Makefile): uv run tasks.py
configs/         serving_config.yaml, training_config.yaml, profiles/{base,finetuned,mock}.yaml
data/            bible, corpus, train/validation/test, qa_*, conversations_*, splits/manifest.json
demo/            app.py, web/index.html, sample_docs/      notebooks/  free-GPU training notebook
human_eval/      blinded sheet builder + scorer           results/  generated reports only
tests/           125 tests (CPU, no network, no Docker)
pyproject.toml + uv.lock   dependencies (uv); requirements*.txt are exported mirrors
RUNBOOK.md       step-by-step implementation guide        model_card.md  DATASHEET.md  LICENSES.md
```
