# Hams RAG — Self-hosted Arabic & English RAG for an enterprise knowledge bank

[![CI](https://github.com/andrew-adel-labib/hams-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/andrew-adel-labib/hams-rag/actions/workflows/ci.yml)

A fully self-hosted, open-source retrieval-augmented generation system over a bilingual
(Arabic / English) knowledge bank, with three search modes behind one API:

| Mode | What it does | Models involved |
|---|---|---|
| **Quick Search** | BM25 keyword search with Arabic/English analysis; ranked snippets with page and score | none (CPU only) |
| **Smart AI Search** | Grounded answer with citations; "not found" instead of guessing | fine-tuned BGE-M3 + fine-tuned reranker + Qwen3-4B (base in the recommended configuration; LoRA optional, section 12) |
| **Interactive AI Search** | Multi-turn chat with session memory, query rewriting, follow-ups, language switching | same + fine-tuned Qwen3-1.7B rewriter |

| Deliverable | Link |
|---|---|
| Fine-tuned embedder | [AndrOidBB7/hams-bge-m3-ft](https://huggingface.co/AndrOidBB7/hams-bge-m3-ft) |
| Fine-tuned reranker | [AndrOidBB7/hams-reranker-ft](https://huggingface.co/AndrOidBB7/hams-reranker-ft) |
| Generator LoRA adapter (Qwen3-4B) | [AndrOidBB7/hams-qwen3-rag-lora](https://huggingface.co/AndrOidBB7/hams-qwen3-rag-lora) |
| Query-rewriter LoRA adapter (Qwen3-1.7B) | [AndrOidBB7/hams-rewriter-lora](https://huggingface.co/AndrOidBB7/hams-rewriter-lora) |
| Dataset (also in `data/`) | [AndrOidBB7/hams-kb-rag](https://huggingface.co/datasets/AndrOidBB7/hams-kb-rag) |
| Demo video | <DEMO_VIDEO_URL> |

All four models and the dataset are public. Results: [`results/before_after.md`](results/before_after.md)
(the before/after table and conclusion), [`results/ablation.md`](results/ablation.md) and sections 12–13 below.

**Recommended configuration: profile `ft_retrieval`**: the fine-tuned embedder, reranker and rewriter with the
base Qwen3-4B generator. An ablation (section 12) showed that the fine-tuned retrieval carries the gains and the
generator LoRA, in its current form, costs answer relevance, citations and abstention. The trade-off is latency:
the base generator's longer answers put Smart AI p95 above the 4 s target on the T4 (section 14).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/results-dark.svg">
  <img alt="Bar charts comparing base, fully fine-tuned and recommended configurations on retrieval nDCG@10, faithfulness, answer relevance, citation precision and recall, not-found F1, false abstentions and Smart AI p95 latency" src="docs/figures/results-light.svg">
</picture>

**Reviewing in five minutes.**
1. Results: [`results/before_after.md`](results/before_after.md) (table, confidence intervals, conclusion), then
   [`results/ablation.md`](results/ablation.md) (why the recommended configuration), then section 13 for latency.
2. Code health: the CI badge above (lint + 214 tests on Linux and Windows), or locally
   `uv sync --frozen && uv run tasks.py check` (CPU only, about a minute).
3. Try it without a GPU: `uv run tasks.py demo-cpu`, then open http://localhost:8000. Quick Search is the real
   BM25 engine; the AI modes use deterministic stand-in models.
4. The full system: `docker compose --env-file .env.ft_retrieval --profile full up -d` on one L4, or the Kaggle
   notebook on 2× T4 (section 7.1). The demo video shows it running.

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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/architecture-dark.svg">
  <img alt="Hams RAG architecture: clients call one FastAPI endpoint with three modes. Quick Search uses BM25 only; Interactive adds session memory and a query rewriter; Interactive and Smart AI Search share a core of dense and sparse retrieval, RRF fusion, a reranker, a calibrated relevance gate, the generator and grounding checks. An ingestion pipeline builds the SQLite chunk store, the Tantivy BM25 index and the Qdrant vector index." src="docs/figures/architecture-light.svg">
</picture>

The generator is the base Qwen3-4B in the recommended configuration and the fine-tuned LoRA in the `finetuned`
profile (section 12). A changed file replaces its old chunks in all three stores (section 8).

| Container | Role | Device |
|---|---|---|
| `api` | FastAPI, Tantivy, chunk store, web UI | CPU |
| `qdrant` | vector index (HNSW, INT8 scalar quantization) | CPU |
| `valkey` | session memory | CPU |
| `tei-embed` / `tei-rerank` | Text-Embeddings-Inference, FP16, dynamic batching | GPU |
| `vllm-gen` | generator, AWQ INT4, prefix caching, chunked prefill, LoRA | GPU (0.45 of 24 GB; `GEN_GPU_UTIL`) |
| `vllm-rewrite` | rewriter (1.7B + LoRA) | GPU (0.22 of 24 GB; `REWRITE_GPU_UTIL`) |

Planned GPU budget on one L4: about 20 GB of 24 GB (0.45 + 0.22 of the GPU reserved by the two vLLM servers,
plus the two TEI servers). The benchmarks ran on 2× T4 instead (section 7.1); memory there is in section 13.
Without Docker (Kaggle 2× T4) the same services run as processes; see [section 7.1](#71-benchmark-hardware-kaggle-2-t4-without-docker).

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
- **Three layers against hallucination:** a calibrated reranker gate, a `NOT_FOUND` sentinel (prompted, and
  trained into the optional generator LoRA), and
  deterministic post-checks (valid citations, numbers present in the cited sources, language drift).

## 4. Models, licenses and commercial use

Licenses as stated on each model card. Disk sizes follow from the parameter count (2 bytes per parameter in
FP16). VRAM is what the benchmarked deployment (2× T4, section 7.1) reserves: vLLM pre-allocates a fixed share of the
GPU (`--gpu-memory-utilization`), most of it KV cache, so reserved memory is larger than the weights.

| Component | Hugging Face | License | Commercial | Disk | VRAM (benchmarked) | CPU | GPU | Quantization | Known limitations |
|---|---|---|---|---|---|---|---|---|---|
| Embedder (fine-tuned) | [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) | MIT | yes | 568M params: 1.1 GB FP16 | ≈1.1 GB weights, inside the API process | yes (slow) | yes | FP16 weights; INT8 vectors in Qdrant | dense head only used |
| Reranker (fine-tuned) | [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | Apache-2.0 | yes | 568M params: 1.1 GB FP16 | ≈1.1 GB weights + activations for 20 pairs | yes (slow) | yes | FP16 | 512-token window |
| Generator + LoRA | [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) | Apache-2.0 | yes | 4.0B params: 8 GB FP16 (merged); adapter 33M params | 12.8 GB reserved on GPU 0 (0.85 × 15 GB: 8 GB weights + KV cache) | possible (GGUF), not benchmarked | yes | FP16 on T4 (benchmarked); AWQ INT4 on the L4 path | weaker in dialect than MSA; short answers (section 14) |
| Rewriter + LoRA | [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | Apache-2.0 | yes | 1.7B params: ≈3.4 GB FP16 (merged); adapter 17M params | 6 GB reserved on GPU 1 (0.40 × 15 GB) | yes (slow) | yes | FP16 | short outputs only |
| Teacher (data only) | Qwen3-32B-AWQ / 14B-AWQ | Apache-2.0 | yes | — | — | — | yes | AWQ | not part of serving |
| Judge (eval only) | Mistral-Small-24B-Instruct-2501 AWQ (T4, used for the results); Mistral-Small-3.1-24B W4A16 (L4 path) | Apache-2.0 | yes | ≈14 GB AWQ | both T4s, serving stack stopped | — | yes | AWQ / W4A16 | not validated against independent human raters (section 14) |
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
- **Generation modes:** `--llm none` (deterministic template data, used by CI) or `--llm openai` (an open
  teacher model, served locally by vLLM, expands the bible, writes prose, and generates and judges queries).
  `openai` here and in `--judge openai` names the OpenAI-compatible HTTP protocol of the local vLLM server; no
  OpenAI or other cloud API is used anywhere in the project.
- **Public data:** MIRACL Arabic (Apache-2.0) as a training regularizer and an out-of-domain check, read from the
  official raw files (`scripts/download_public_data.py`; `--langs ar en` adds English, whose corpus is ~33M passages).
- **License:** synthetic data and code under the project license (see `LICENSES.md`); MIRACL under Apache-2.0.

`data/` holds the exact dataset used for fine-tuning and for every reported result: the teacher-generated
version published as [AndrOidBB7/hams-kb-rag](https://huggingface.co/datasets/AndrOidBB7/hams-kb-rag), with SHA-256 hashes
of every file in `data/splits/manifest.json`. Counts per split and bucket: [`DATASHEET.md`](DATASHEET.md).
The held-out test split has 254 retrieval queries, 264 QA questions (Smart AI) and 66 conversation turns
(Interactive). `uv run tasks.py data --force` regenerates the small deterministic **template** dataset instead
(no LLM, seconds), which the tests use when no teacher dataset is present.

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
| Data | KB train split + augmentations (≤30%) + MIRACL ar (en optional) |
| Hyperparameters | L4: 2 epochs, batch 128, LR 1e-5, BF16. T4: 3 epochs, batch 64, LR 2e-5, FP16, validation every 10 steps (the whole T4 run is ~60 steps; at 1e-5 it did not move the model measurably). Both: warmup 0.1, weight decay 0.01, linear decay, early stopping on validation macro nDCG@10 (patience 3), best checkpoint kept |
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
Normalization is described in section 3 (code: `hams_rag/text/normalize.py`). Augmentation is applied to the training
split only (≤30%). In the published dataset it added 258 rows: 160 typos, 87 orthographic variants (hamza, alef
and ya forms, diacritics) and 11 numeral-script swaps (Western ↔ Eastern Arabic digits); see `DATASHEET.md`.
Teacher back-translation Arabic↔English is implemented (`hams_rag/data/builders.py`) but contributed no accepted
rows in this run; cross-lingual coverage comes instead from the dedicated `xl_ar2en` / `xl_en2ar` query buckets,
which the teacher writes directly.

### 6.5 Latency work after fine-tuning
Matryoshka truncation, INT8 vectors, FP16 TEI with dynamic batching, AWQ/FP8 generator, prefix caching,
the rewrite gate, and precomputed follow-ups. Every attempt, including failures, is in `results/optimization_log.md`.

### 6.6 Free GPUs
`notebooks/free_gpu_finetune.ipynb` runs the whole training side on a free Kaggle/Colab T4. The `t4` preset
uses FP16 with smaller batches; every run pushes checkpoints to the Hub and resumes automatically.
`notebooks/kaggle_benchmark.ipynb` runs the before/after benchmarks on the same free hardware (section 7.1).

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
`docker compose up -d` starts the CPU-only part (API, Qdrant, Valkey: Quick Search, as the brief requires);
the full GPU stack in the recommended configuration is
`docker compose --env-file .env.ft_retrieval --profile full up -d` (or `uv run tasks.py serve --profile
ft_retrieval`).
Plain `python ...` works the same after activating the environment
(`.venv\Scripts\activate` on Windows, `source .venv/bin/activate` on macOS/Linux).

**Two-pass judging.** The 24B judge does not fit on the L4 next to the serving stack, so
`bench-generation` runs with `--judge none` while the stack is up and saves every answer; `tasks.py judge`
then stops the stack, starts the judge container alone, scores the saved answers with
`scripts/judge_outputs.py` (resumable) and stops it. Metric definitions are shared
(`hams_rag/eval/generation.py`), so the result is identical to a one-pass run.

### 7.1 Benchmark hardware: Kaggle 2× T4 without Docker

> **Deviation from the brief, stated up front.** The brief names one NVIDIA L4 (24 GB). The published numbers in
> `results/` were measured on a free **Kaggle notebook with 2× NVIDIA T4 (16 GB each)**, because no L4 was
> available at no cost. Every run records its exact hardware, driver, library versions and git commit in
> `results/environment_<run>.json`.

**What this does and does not affect.**

- **Before vs after is a fair comparison.** Both profiles run on identical hardware, software, settings and test
  data; only the model paths differ (`.env.base` vs `.env.finetuned`). Quality metrics (Recall, MRR, nDCG,
  faithfulness, citations, not-found F1, …) do not depend on the GPU.
- **Absolute latency and throughput are T4 numbers.** The T4 (Turing) has no BF16 and no Marlin kernels, and
  vLLM runs its V0 engine on it, so the benchmarked generator runs in FP16 (table below). An L4 is a newer
  architecture and is expected to be faster; the L4 targets in section 13 are therefore checked against T4 numbers, which
  is the conservative direction. The L4 path (`docker compose`, RUNBOOK Phases 5–8) runs the same benchmark
  scripts, but it was not executed for the published results: no L4 was available.
- **Serving topology.** One L4 holds everything; on 2× T4 the generator has GPU 0 and the rewriter, the API and the
  embedder/reranker share GPU 1. The judge (section 7, two-pass) uses both GPUs with tensor parallelism while the stack
  is stopped.

**How it is served without Docker.** Kaggle has no Docker, so `scripts/native_stack.py` starts the same services
as ordinary processes on the same ports; `--native` switches any task to it:

| Service | Docker (L4) | Native (`--native`, 2× T4) |
|---|---|---|
| vector store | `qdrant/qdrant:v1.19.0` container | Qdrant v1.19.0 static binary (same release) |
| generator | `vllm/vllm-openai:v0.9.2`, Qwen3-4B AWQ-Marlin + runtime LoRA, prefix caching + chunked prefill | vLLM 0.9.2 in its own Python 3.12 env, GPU 0, **FP16 Qwen3-4B** (the LoRA's training base) for both profiles; fine-tuned = LoRA **merged** into it; **no** prefix caching / chunked prefill |
| rewriter | vLLM container, Qwen3-1.7B + runtime LoRA | vLLM 0.9.2, GPU 1, FP16 Qwen3-1.7B; fine-tuned = LoRA merged |
| embedder / reranker | TEI containers, FP16 | sentence-transformers in the API process, FP16, GPU 1 |
| sessions | Valkey | in-memory (one API process) |
| judge | Mistral-Small-3.1-24B W4A16 | Mistral-Small-24B-Instruct-2501 AWQ, tensor parallel 2 (W4A16 needs Marlin, i.e. Ampere+) |

Why the generator differs on T4: two Triton kernels that vLLM 0.9.2 uses on the L4 path do not compile on Turing
(`PassManager::run failed`): prefix-prefill (prefix caching, chunked prefill) and runtime LoRA ("punica"); AWQ on
Turing would also fall back from Marlin to the slower plain kernel. So `native_stack.py` merges each adapter into its FP16 training base
(`scripts/merge_lora.py`: exact, W + (α/r)·BA in FP32 on the CPU, saved FP16, served under the adapter's name)
and the base profile serves the same FP16 Qwen3-4B. Before and after therefore differ only in the fine-tuning,
and the merged model reproduces the adapter's outputs to FP16 rounding. Absolute T4 latencies have no prefix
cache and so are pessimistic for repeated system prompts. `HAMS_NATIVE_LORA=runtime` and
`HAMS_NATIVE_PREFIX_CACHE=1` restore the L4 behaviour on Ampere+ GPUs.

Both profiles are judged by the same judge in a given run, so judge metrics compare base vs fine-tuned fairly, but
judge scores from the Docker and native paths are not interchangeable. The judge was not calibrated against
independent human raters, so its scores support the before/after comparison rather than absolute claims.

```text
python tasks.py native-setup                                  # vLLM env + Qdrant binary (once per session)
python tasks.py evaluate --native --profile base --duration 60
python tasks.py evaluate --native --profile finetuned --duration 60
python tasks.py judge human-sheet report --native
python tasks.py serve prepare bench-retrieval bench-generation --native --profile ft_retrieval   # ablation
python tasks.py judge --native --judge-profiles ft_retrieval && python scripts/ablation_report.py
```

The notebook `notebooks/kaggle_benchmark.ipynb` wraps exactly these commands in four runs (`check`, `base`,
`finetuned`, `judge`) that move their results between sessions through a private Hub repo
(`tasks.py push-results` / `pull-results`). `--duration 60` halves the concurrency step to fit Kaggle's session
limit; the setting is recorded in `results/environment_<run>.json`. The whole native flow is rehearsed on CPU with
`python tasks.py native-setup serve index calibrate restart-api bench --native --profile mock`.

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

With the stack running (`uv run tasks.py serve --profile ft_retrieval`, the recommended configuration), open
http://localhost:8000: the API container serves the
web UI. The UI lets you pick a mode, ask in Arabic or English
(right-to-left text is handled automatically), and see streamed answers with clickable citations, the rewritten
query, follow-up suggestions, a per-stage latency timeline, and document upload. With no GPU at all,
`uv run tasks.py demo-cpu` runs it on stand-in models. `GET /v1/debug/retrieval?query=…` shows BM25, dense, hybrid and
reranked results side by side. The demo video follows [`demo/VIDEO_SCRIPT.md`](demo/VIDEO_SCRIPT.md): every
requirement of the brief (three modes, 4 Arabic + 4 English + 2 mixed queries, cross-lingual, long and numeric
questions, a multi-turn session, citations, latency, before vs after), with the exact queries.

## 11. Benchmarking

| Script | Measures | Output |
|---|---|---|
| `benchmark_retrieval.py` | Recall@1/5/10/20, Hit@k, MRR, nDCG@10 (+95% CI) per mode, bucket, slice; BM25 vs dense vs hybrid vs hybrid+rerank; interactive raw/rewriter/gold; MIRACL OOD | `results/retrieval_report_<profile>.md` |
| `benchmark_generation.py` + `judge_outputs.py` | faithfulness, answer relevance, context P/R, ALCE citation P/R, hallucination rates, not-found P/R/F1, number accuracy, BLEU/chrF/ROUGE-L (Arabic-safe), language correctness | `results/generation_report_<profile>.md` |
| `benchmark_latency.py` | per-stage avg/p50/p95/p99/max, TTFT, first result, top-k sweeps, 1k/10k/100k corpus scaling, HTTP end-to-end, settings and longest input | `results/latency_<profile>.md` |
| `benchmark_concurrency.py` | 1/2/4/8/16 users per mode + mixed: avg, p95, QPS, TTFT, GPU and host memory, failures, knee | `results/concurrency_<profile>.md` |
| `combine_reports.py` | before and after side by side, under the file names the brief lists | `results/{retrieval,generation,latency,concurrency}_report.md` |
| `error_analysis.py` | candidates in all 9 required categories, both profiles | `results/error_analysis.md` |
| `compare_before_after.py` | the before/after table with paired bootstrap Δ, CI, p | `results/before_after.md` |
| `make_architecture.py` | the architecture diagram in section 2 | `docs/figures/architecture-{light,dark}.svg` |
| `make_figures.py` | the results chart at the top of this README, from the files in `results/` | `docs/figures/results-{light,dark}.svg` |
| `ablation_report.py` | base vs fine-tuned vs fine-tuned retrieval + base generator, paired bootstrap per question, answer latency | `results/ablation.md` |
| `human_eval/make_sheet.py`, `score.py` | 30 items (10 AR, 10 EN, 10 mixed/cross-lingual) × 2 systems, 5 criteria, inter-rater κ when there are two raters | `results/human_eval.json`, `results/eval_rater.csv` |

The HTTP latency and concurrency benchmarks send `"no_cache": true` (a request field; the deployment keeps its
answer and rewrite caches). The test set is a few hundred questions replayed for minutes, so with the cache on
most Smart AI requests become cache hits and the numbers describe the cache, not the models. Each concurrency
level also reports its cache-hit rate (0 with `no_cache`; `--use-cache` measures the cached deployment instead).

## 12. Results

Measured on Kaggle 2× T4 (section 7.1); every number below is copied from the generated file named next to it, and the
hardware and commit of each run are in `results/environment_<run>.json`. Before and after ran on the same
hardware, code and settings. Base results come from three runs on code that is identical for each part:
retrieval and generation at `e007d21`, in-process latency at `64b757f`, HTTP latency and concurrency at
`6faf9c3`, with `--resume` skipping parts already measured (`results_present_at_start` lists them). Fine-tuned
and judge runs are both at `6faf9c3`.

**Verdict** (full table, CIs and written conclusion: `results/before_after.md`). Fine-tuning clearly improved
**retrieval**, mostly cross-lingual and through the reranker, and improved **grounding and language**, but made
answers **less complete and quicker to abstain**. Latency **cost** is unchanged. The ablation below traces the
answer losses to the generator LoRA alone; without it, the fine-tuned system is better than base on every
answer metric that moved.

| | Base | Fine-tuned | Source |
|---|---|---|---|
| nDCG@10, served config (hybrid + rerank) | 0.819 | **0.873** | `retrieval_report_*.md` |
| nDCG@10 cross-lingual (Δ 95% CI, p) | 0.705 | **0.811** ([0.070, 0.144], p = 0.0005) | `before_after.md` |
| Recall@1 / Recall@5, served config | 0.677 / 0.913 | **0.784 / 0.937** | `retrieval_report_*.md` |
| Dense only, nDCG@10 (embedder effect) | 0.820 | 0.823 | `retrieval_report_*.md` |
| MIRACL-ar dev, out of domain, nDCG@10 | 0.900 | 0.893 | `retrieval_report_*.md` |
| Faithfulness (judge) | 0.912 | 0.915 | `generation_report_*.md` |
| Hallucination rate, answerable | 0.184 | **0.152** | `before_after.md` |
| Interactive faithfulness / hallucination rate | 0.829 / 0.328 | **0.908 / 0.177** | `generation_report_*.md` |
| Answer relevance (judge) | **0.875** | 0.766 | `before_after.md` |
| Citation precision / recall | **0.857 / 0.834** | 0.740 / 0.736 | `before_after.md` |
| Not-found F1 (false-abstain rate) | **0.571 (5.9%)** | 0.419 (9.5%) | `generation_report_*.md` |
| Language correctness / number accuracy | 0.996 / 0.987 | **1.000 / 0.991** | `generation_report_*.md` |
| chrF / ROUGE-L vs reference | 36.7 / 0.355 | **47.6 / 0.482** | `generation_report_*.md` |
| Rater evaluation, faithfulness / citation quality (1–5) | 4.07 / 3.90 | **4.67 / 4.47** | `human_eval.json` |
| Rater evaluation, meaning / completeness (1–5) | 3.70 / 3.57 | 3.87 / 3.67 | `human_eval.json` |
| Rater evaluation, fluency AR / EN (1–5) | 4.25 / **4.90** | **4.45** / 4.60 | `human_eval.json` |

Judge: Mistral-Small-24B-Instruct-2501 (AWQ), the same for both profiles.

**Ablation: which fine-tuned component helps the answers?** (`results/ablation.md`, paired bootstrap over the
same 264 Smart AI questions.) Profile `ft_retrieval` keeps the fine-tuned embedder, reranker and rewriter and
puts the base Qwen3-4B back as generator; its retrieval is identical to `finetuned`.

| Smart AI Search | Base | Fine-tuned (all) | **Fine-tuned retrieval + base generator** |
|---|---|---|---|
| nDCG@10 (hybrid + rerank) | 0.819 | 0.873 | **0.873** |
| Faithfulness (judge) | 0.912 | 0.915 | **0.916** |
| Answer relevance (judge) | 0.875 | 0.766 | **0.887** |
| Citation precision / recall | 0.857 / 0.834 | 0.740 / 0.736 | 0.835 / 0.827 |
| False-abstain rate (answerable) | 5.9% | 9.5% | **3.2%** |
| Not-found F1 | 0.571 | 0.419 | **0.667** |
| Hallucination rate (answered, answerable) | 0.184 | **0.152** | 0.167 |
| chrF vs reference | 36.7 | **47.6** | 35.6 |
| Smart AI total p95, answer timings (T4) | 5.27 s | **3.91 s** | 6.61 s |

Removing the generator LoRA raises relevance by 0.117 (95% CI [0.074, 0.162], p = 0.0005), citation precision
and recall by about 0.10 (p ≤ 0.003) and cuts false abstentions from 9.5% to 3.2% (p = 0.0005), with the same
faithfulness (p = 0.72). Against base, fine-tuned retrieval cuts false abstentions from 5.9% to 3.2% (p = 0.033).
The LoRA's only significant gain is closeness to the reference style (chrF +12.9). Interactive shows the same
pattern (relevance 0.836 vs 0.755, p = 0.048; false abstentions 7.6% vs 22.7%, p = 0.0035). Hence the
recommended configuration `ft_retrieval`, for answer quality. Its price is latency: the base generator writes
longer answers, so its Smart AI p95 (6.61 s on the T4) is above the 4 s target that the fine-tuned generator
meets (3.91 s). The choice is therefore quality first; where the 4 s target is binding, the answer-token cap
(O17) or the fine-tuned generator are the options (`results/ablation.md`).

**Rater evaluation.** 30 test questions × 2 systems = 60 answers (`human_eval/make_sheet.py`, scored by
`human_eval/score.py`), rated on five criteria from 1 to 5. Scores were pre-filled by an AI assistant and then
reviewed item by item by the author, who changed 17 of the 300 scores; ratings and notes are in
`results/eval_rater.csv`. With one rater there is no inter-rater agreement, and since 94% of the final
scores equal the AI pre-fill, these are AI-assisted ratings checked by one person, not an independent human panel.
They favour the fine-tuned system on faithfulness and citation quality and show no clear difference in meaning or
completeness (`before_after.md`, conclusion). The root causes, both of the gains and
of the regressions, are in `results/error_analysis.md` (R1–R7), and the attempted optimizations in
`results/optimization_log.md`.

## 13. Latency and concurrency

Targets (p95, one L4): Quick Search < 100 ms; Smart AI TTFT < 1.5 s and total < 4 s; rewrite < 200 ms. Measured on
2× T4 in FP16, without prefix caching (section 7.1), with the answer and rewrite caches **bypassed** (`no_cache`, section 11).
Sources: `results/latency_{base,finetuned}.md` and `results/concurrency_{base,finetuned}.md`.

| p95 | Base | Fine-tuned | Target |
|---|---|---|---|
| Quick Search, in process / HTTP | 4.4 / 7.5 ms | 4.7 / 7.3 ms | < 100 ms ✓ |
| Quick Search at 100k chunks (MIRACL distractors) | 27.5 ms | 22.3 ms | ✓ |
| Smart AI TTFT, HTTP | 0.56 s | 0.61 s | < 1.5 s ✓ |
| Smart AI total, HTTP | 5.74 s | 3.99 s | < 4 s: base ✗, fine-tuned at the limit |
| Interactive total, HTTP | 5.65 s | 3.95 s | |
| Query rewrite, in process | 0.27 s | 0.29 s | < 0.2 s ✗ |
| Retrieval + rerank at 1k / 10k / 100k chunks | 255 / 305 / 438 ms | 428 / 290 / 401 ms | |

Under load (60 s per level, no failures at any level): Quick Search holds about 155–200 q/s, with p95 under
120 ms at 16 users. Smart AI saturates the generator at about 2.4 q/s for both profiles. Its p95 grows from
5.0 / 4.6 s with 1 user to 17.1 / 11.7 s with 16 users (base / fine-tuned). The highest load with Smart AI
p95 < 4 s is none for base and 2 users for fine-tuned. Host RAM used peaks at 21.2 GB (whole VM, including the
vLLM processes). GPU memory peaks at 26.5 GB across both T4s; that is a reservation, not a requirement: vLLM
pre-allocates 0.85 of GPU 0 and 0.40 of GPU 1, mostly for KV cache, while the weights of all four models total
about 13.6 GB in FP16. On one L4 the Docker path reserves 0.45 + 0.22 of 24 GB for the AWQ generator and the rewriter plus the
TEI servers, about 20 GB in total (section 2). Full tables: `results/latency_report.md`, `results/concurrency_report.md`.
The longest test query is 184 characters; the prompt holds up to 2,500 context tokens.

Smart AI total time is dominated by generating up to 160 tokens in FP16 on a T4, at about 2–4 s. Two runs of the
identical base stack differed by 43% in p95, so the fine-tuned stack's lower p95 (shorter answers) is likely but
not established. Answer length and the token cap (O17), speculative decoding (O3) and prefix caching on an L4
(O4) are the levers; see `results/optimization_log.md`.

## 14. Known limitations

- **Benchmark hardware.** Measured on 2× T4 16 GB instead of the L4 24 GB the brief names (section 7.1). Before/after
  deltas are unaffected; absolute latency and throughput are T4 figures.
- **Synthetic data.** The knowledge bank is fictional and generated from one bible; the teacher shares a model
  family with the generator. Mitigations: automatic quality filters (`DATASHEET.md`), an overlap cap between
  queries and passages, and MIRACL as an out-of-domain check.
- **Arabic PDFs** produced in visual order cannot be fully recovered by text extraction. DOCX/HTML are preferred;
  scanned PDFs (no text layer) are rejected because OCR is not included.
- **Light stemming** misses broken plurals (كتاب/كتب) in Quick Search. The dense retriever covers them in AI modes.
- **LLM judge metrics** depend on the judge, which was not calibrated against independent human raters; the
  rater evaluation (section 12) is only a partial check.
- **Single API process**, because Tantivy allows one writer. Reads scale on the thread pool and the event loop.
- **Speculative decoding together with LoRA** depends on the vLLM version; the merged-model path is provided.
- **Fine-tuned generator trade-off.** It is more grounded but less complete and abstains more (answer relevance
  0.875 → 0.766, false abstentions 5.9% → 9.5%; `results/error_analysis.md` R1–R2). Its SFT targets were short,
  single-citation answers, and the model copied that style. The ablation confirms the cause, so the
  recommended configuration (`ft_retrieval`) does not use the adapter.
- **The recommended configuration is slower in the tail on T4.** With the base generator, Smart AI p95 is
  6.61 s (Interactive 6.73 s) against 3.91 s for the fully fine-tuned system, in the answer timings of
  `results/ablation.md`; it misses the 4 s target. Measured in a separate Kaggle session, so the exact gap is
  uncertain (sessions varied by up to 43%); the answer-token cap (O17) is the lever.
- **The query rewriter lowers retrieval** compared with the raw follow-up (Interactive nDCG@10 0.676 vs 0.834,
  fine-tuned; R3): it sometimes switches to English or picks the wrong antecedent.
- **Embedder fine-tuning had no measurable effect** (dense nDCG@10 0.820 → 0.823); the retrieval gain comes from
  the reranker.
- **Hybrid candidate recall caps the reranker** at Recall@5 0.937 (R5): equal-weight fusion with a weak BM25 drops
  positives that dense retrieval alone keeps (Recall@20 0.965).
- **Latency on T4** misses the 4 s Smart AI p95 target for base; single-run Kaggle numbers vary by up to 43%.
- **Synthetic knowledge bank inconsistencies** across language versions (R7) cap the achievable accuracy.
- **The rater evaluation** has one rater and AI pre-filled scores (17 of 300 changed on review), 30 answers per system;
  a second independent rater would give agreement (κ, supported by `score.py`) and tighter intervals.

## 15. Possible improvements

In order of expected value, from the error analysis (`results/error_analysis.md`):

1. **Retrain the generator LoRA** with multi-fact, per-sentence-cited and partially answerable targets, and add
   a guard that regenerates once when the model abstains despite a high reranker relevance (R1, R2).
2. **Retrieve with the raw and the rewritten follow-up and fuse them**, and make rewrites keep the user's language
   (R3). This is cheap and attacks the largest Interactive retrieval loss.
3. **Raise candidate recall before reranking**: rerank the union of dense top 20 and BM25 top 10, or weight dense
   higher in RRF (R5; ceiling 0.937 → 0.965).
4. **Make `ft_retrieval` the default deployment profile** (done as a recommendation; the ablation is in
   `results/ablation.md`), and repeat the same ablation after retraining the generator LoRA (1) to decide
   whether the adapter comes back.
5. **Latency:** a lower answer-token cap (O17), speculative decoding (O3), and prefix caching on Ampere+ (O4).
6. **Evaluation fixes:** digit normalization for the judge, a minimum length for language scoring, a negation
   lexicon (R6); and conflict detection for the knowledge bank at ingestion (R7).

Longer term: ColBERT/sparse heads of BGE-M3 as a third retrieval leg; listwise distillation of the reranker from a larger
LLM; OCR (e.g. an open Arabic-capable OCR) for scanned PDFs; Arabic morphological analysis (CAMeL Tools) for
Quick Search; KV-cache offloading for longer conversations; a dialect-specific fine-tuning round; a smaller
distilled generator for CPU-only deployment.

## 16. Repository layout

```
hams_rag/        package: text, ingest, index, search, models, generation, interactive, data, training, eval, api
scripts/         prepare_data, build_index, ingest, infer, train_*, calibrate_reranker, build_sft_data,
                 benchmark_*, judge_outputs, error_analysis, compare_before_after, combine_reports, download_public_data,
                 quantize_awq, merge_lora, hub (pull/push models, dataset, results), native_stack (serving without Docker),
                 make_architecture, make_figures (README figures)
tasks.py         cross-platform task runner (replaces the Makefile): uv run tasks.py
configs/         serving_config.yaml, training_config.yaml, profiles/{base,finetuned,ft_retrieval,mock}.yaml
data/            bible, corpus, train/validation/test, qa_*, conversations_*, splits/manifest.json
demo/            app.py, web/index.html, sample_docs/      notebooks/  free-GPU training + benchmark notebooks
human_eval/      rating sheet builder + scorer            results/  generated reports only
docs/figures/    README figures (SVG, light + dark), generated by scripts/make_*.py
tests/           214 tests (CPU, no network, no Docker; a few skip when an optional tool is missing)
.github/         CI: lint + tests on Linux and Windows, dataset hash check
pyproject.toml + uv.lock   dependencies (uv); requirements*.txt are exported mirrors
RUNBOOK.md       step-by-step implementation guide        model_card.md  DATASHEET.md  LICENSES.md  LICENSE (Apache-2.0)
```
