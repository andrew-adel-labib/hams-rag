# Hams RAG — Implementation Runbook

| | |
|---|---|
| **Document** | Step-by-step procedure from a fresh machine to the submitted assessment |
| **Applies to** | Repository version 0.1.0 (uv-managed, `tasks.py` task runner) |
| **Platforms** | Windows 10/11, macOS, Linux. No shell scripts, no `make`, no `sed`; every command is identical on all three |
| **Machines** | Your laptop (any OS) · Kaggle or Colab free T4 (data + training) · Google Cloud `g2-standard-8` with one NVIDIA L4 (benchmarks) |
| **Estimated effort** | 25–35 hours of elapsed time, of which about 8 are hands-on |

---

## Contents

0. [How to read this runbook](#0-how-to-read-this-runbook)
1. [Phase 1 — Workstation setup](#phase-1--workstation-setup-laptop-30-min)
2. [Phase 2 — Repository and Hugging Face namespace](#phase-2--repository-and-hugging-face-namespace-15-min)
3. [Phase 3 — Dataset generation](#phase-3--dataset-generation-kaggle-t42-35-h)
4. [Phase 4 — Fine-tuning](#phase-4--fine-tuning-kaggle-610-h-across-sessions)
- [Path K — Phases 5–8 on Kaggle 2× T4, without Docker](#path-k--phases-58-on-kaggle-2-t4-without-docker) (use instead of 5–8 when no L4 is available)
5. [Phase 5 — L4 machine provisioning](#phase-5--l4-machine-provisioning-1-h)
6. [Phase 6 — Baseline evaluation (before fine-tuning)](#phase-6--baseline-evaluation-before-fine-tuning-l4-23-h)
7. [Phase 7 — Fine-tuned evaluation (after fine-tuning)](#phase-7--fine-tuned-evaluation-after-fine-tuning-l4-23-h)
8. [Phase 8 — LLM-judge scoring](#phase-8--llm-judge-scoring-l4-13-h)
9. [Phase 9 — Human evaluation](#phase-9--human-evaluation-23-h-of-rater-time)
10. [Phase 10 — Analysis and reports](#phase-10--analysis-and-reports-34-h)
11. [Phase 11 — Documentation and demo video](#phase-11--documentation-and-demo-video-23-h)
12. [Phase 12 — Submission rehearsal](#phase-12--submission-rehearsal-30-min)
- [Appendix A — Task reference](#appendix-a--task-reference)
- [Appendix B — Migration from the Makefile](#appendix-b--migration-from-the-makefile)
- [Appendix C — Environment variables per operating system](#appendix-c--environment-variables-per-operating-system)
- [Appendix D — Troubleshooting](#appendix-d--troubleshooting)
- [Appendix E — Changing dependencies](#appendix-e--changing-dependencies)

---

## 0. How to read this runbook

**Phase structure.** Every phase states its *objective*, its *prerequisites*, the *procedure*, the *outputs*
it must produce, and an **acceptance gate**. Do not start a phase until the previous gate passes; a failed
gate is cheaper to fix where it occurs than three phases later.

**Command conventions.**

| Convention | Meaning |
|---|---|
| `uv run tasks.py <task>` | A repeatable project step. `uv run tasks.py` alone lists all tasks; Appendix A describes each |
| `uv run tasks.py <task> --dry-run` | Prints the exact commands the task would run, without running them |
| `uv run python scripts/<name>.py …` | A script called directly, when you need options the task does not expose |
| `!python …` | A notebook cell on Kaggle/Colab (only in Phases 3–4) |
| `NAME` | Your Hugging Face user or organisation name |

**Ground rules (apply to every phase).**

1. Every number in the final report comes from a script and is saved under `results/`. No hand-typed metrics.
2. Test data never touches training. The split is by document and is frozen in `data/splits/manifest.json`.
3. Final benchmarks run on one NVIDIA L4 (24 GB) when one is available. Without L4 access, Path K runs the same
   benchmarks on Kaggle's free 2× T4, and the README states the deviation (section 7.1). Before and after always run on
   the same hardware. Larger GPUs may be used only for offline data generation, and the README says so.
4. Every model, dataset and container image has its license recorded in `LICENSES.md` before it is used.
5. Secrets (the Hugging Face token) live in environment variables, never in committed files.

---

## Phase 1 — Workstation setup (laptop, 30 min)

**Objective.** A working development environment that runs the full pipeline on CPU with stand-in models.

**Prerequisites.** Internet access; about 3 GB of free disk space.

### 1.1 Install uv

uv installs Python 3.12 by itself, creates the project environment (`.venv`) and installs the exact
versions recorded in `uv.lock`. Install it once per machine with your platform's package manager:

| Platform | Command |
|---|---|
| Windows | `winget install --id=astral-sh.uv -e` |
| macOS | `brew install uv` |
| Linux (Ubuntu/Debian) | `sudo apt install -y pipx` then `pipx install uv` and `pipx ensurepath` |
| Any OS that already has Python | `python -m pip install --user uv` |

Open a **new** terminal (so `uv` is on the `PATH`) and confirm:

```text
uv --version
```

### 1.2 Unpack the project and create the environment

Extract `hams-rag.zip` with your file manager (or `python -m zipfile -e hams-rag.zip .`), then:

```text
cd hams-rag
uv sync --frozen                     # Python 3.12 + runtime + dev tools, exact versions from uv.lock
uv run tasks.py doctor               # environment report
```

`--frozen` installs exactly what `uv.lock` specifies and fails rather than re-resolving. Use it everywhere
except when you deliberately change dependencies (Appendix E).

On a laptop, `doctor` reports `torch` and the GPU as warnings; this is expected, as both are only needed
on the training and benchmark machines.

### 1.3 Verify the codebase

```text
uv run tasks.py check                # ruff + 125 unit tests
uv run tasks.py smoke                # every stage end to end on CPU: data, index, retrieval,
                                     # generation, two-pass judging, latency, tests
uv run tasks.py clean                # removes the index, caches and smoke artefacts
uv run tasks.py demo-cpu             # web UI with stand-in models; stop with Ctrl+C
```

While `demo-cpu` runs, open <http://localhost:8000> and try all three modes in Arabic and English (the
suggested queries are in `demo/sample_queries.txt`).

**Outputs.** `.venv/`; temporary smoke results (removed by `clean`).

> **Acceptance gate 1.** `doctor` ends with *All required checks passed*; `check` reports
> no failures (`202 passed, 12 skipped` on a clean Linux install); `smoke` ends with *Smoke passed*; the demo
> answers in both languages with citations.

---

## Phase 2 — Repository and Hugging Face namespace (15 min)

**Objective.** A private, versioned repository whose configuration points at your Hugging Face namespace.

**Prerequisites.** Gate 1 passed; a GitHub account; a Hugging Face account with a **write** access token
(Settings → Access Tokens).

**Procedure.**

1. Create an empty **private** repository on GitHub named `hams-rag`.
2. Point the configuration at your namespace (this replaces every `<hf-user>` placeholder in the configs,
   README and model card):

   ```text
   uv run tasks.py set-hf-user --hf-user NAME
   ```
3. Make your token available to the current terminal (per-OS syntax in Appendix C). Do **not** write it into
   `.env.base` or `.env.finetuned`; those files are committed.
4. Version the project:

   ```text
   git init
   git add .
   git commit -m "Initial implementation"
   git branch -M main
   git remote add origin https://github.com/NAME/hams-rag.git
   git push -u origin main
   ```

**Outputs.** Private repository with the initial commit.

> **Acceptance gate 2.** `uv run tasks.py doctor` shows *Hub namespace: set* and *HF_TOKEN: set*;
> `git status` reports a clean working tree.

---

## Phase 3 — Dataset generation (Kaggle T4×2, 3–5 h)

**Objective.** The full teacher-generated bilingual dataset, frozen and stored in a private Hub dataset repository.

**Prerequisites.** Gate 2 passed; a Kaggle account with phone verification (needed for GPU and Internet).

**Procedure.**

1. Upload `hams-rag.zip` as a **private Kaggle Dataset** named `hams-rag`.
2. Import `notebooks/free_gpu_finetune.ipynb` into a new Kaggle notebook. Settings: Accelerator **GPU T4 ×2**,
   Internet **On**. Add the secret `HF_TOKEN` (Add-ons → Secrets).
3. Run **cells 1–3**. They copy the project to a writable folder, install the dependencies, log in to
   Hugging Face and write your namespace into the configs (edit `HF_USER` in cell 3 first).
   Installation uses `uv pip install --system`: the notebook kernel runs the machine's own Python, so
   packages installed into a `.venv` would be invisible to it.
4. Uncomment and run **cell 4b**. It serves the teacher (Qwen3-14B-AWQ, tensor-parallel across both T4s),
   generates the dataset, stops the teacher, and stores the dataset in your private Hub repository:

   ```text
   !python scripts/prepare_data.py --llm openai --teacher-url http://localhost:8000/v1 \
          --teacher-model Qwen/Qwen3-14B-AWQ --expand-topics 80 --llm-prose --concurrency 32
   !python scripts/hub.py push-data --hf-user {HF_USER}
   ```
   The upload includes `data/prep_index`, which the training scripts read; later sessions restore everything
   with `!python scripts/hub.py pull-data --hf-user {HF_USER}`.
5. Run **cell 5** to download the public regulariser (MIRACL Arabic/English, Apache-2.0).
6. Check the coverage in `data/dataset_stats.json`: at least **150 test queries** in each of `ar`, `en`, `mixed`,
   `xl_ar2en`, `xl_en2ar`, and at least **60** in `dialect`.
7. **Review by hand**: 300 test queries, 150 reference answers and 50 conversations. Correct errors at the
   source (the bible or the generator), regenerate, and record what you checked and fixed in `DATASHEET.md`.

**Outputs.** Private Hub dataset `NAME/hams-kb-rag`; updated `DATASHEET.md`.

> **Acceptance gate 3.** The coverage thresholds in step 6 are met; `data/splits/manifest.json` records
> `"llm": "openai"`; the hand-review notes are in `DATASHEET.md`.

---

## Phase 4 — Fine-tuning (Kaggle, 6–10 h across sessions)

**Objective.** Four fine-tuned components on the Hub: embedder, reranker, generator LoRA, rewriter LoRA.

**Prerequisites.** Gate 3 passed. In a new session, run cells 1–3, then
`!python scripts/hub.py pull-data --hf-user {HF_USER}` instead of regenerating the data.

**Procedure.** Inside the notebook everything is installed system-wide, so commands use plain `python`.

1. **Smoke-train first** (about 5 minutes). It catches version and memory problems before the long runs:

   ```text
   !python scripts/train_embeddings.py --preset smoke --no-resume
   !python scripts/train_reranker.py   --preset smoke --no-resume
   ```
   Then discard the smoke outputs in a Python cell:
   `import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ("models", "results/train_logs")]`
2. **Embedder and reranker** (cells 7–8). Every run pushes checkpoints and resumes automatically after a
   session limit:

   ```text
   !python scripts/train_embeddings.py --preset t4 --push --eval-base
   !python scripts/train_reranker.py   --preset t4 --push
   ```
   Run the ablations listed in the README (one per session) the same way.
3. **SFT data with the fine-tuned retrieval** (cell 9: local backends, then index, calibrate and build).
4. **Generator and rewriter LoRA** (cells 10–11):

   ```text
   !python scripts/train_lora.py --task generator --preset t4 --push
   !python scripts/train_lora.py --task rewriter  --preset t4 --push
   ```
5. **Keep the training logs** (cell 12), then download `results/train_logs/` into your repository and commit it.

> **Generator size.** The project trains and serves **Qwen3-4B** everywhere: the `t4` preset trains it,
> `GEN_MODEL=Qwen/Qwen3-4B-AWQ` serves it in both `.env` files, and `configs/profiles/base.yaml` uses it for the
> baseline. To use Qwen3-8B instead (only trainable on an L4 or larger), change all three together:
> `generator_lora.base_model` in `configs/training_config.yaml`, `GEN_MODEL` in both `.env` files, and `llm.model`
> in `configs/profiles/base.yaml`, then train with `uv run tasks.py lora --preset l4`.

**Outputs.** Hub models `NAME/hams-bge-m3-ft`, `NAME/hams-reranker-ft`, `NAME/hams-qwen3-rag-lora`,
`NAME/hams-rewriter-lora`; `results/train_logs/` committed.

> **Acceptance gate 4.** All four repositories exist and contain a final model; the embedder log shows the
> fine-tuned validation nDCG@10 above the base model's (`--eval-base`).

---

## Path K — Phases 5–8 on Kaggle 2× T4, without Docker

**Objective.** The complete before/after measurement and judge scoring on free hardware: the same tasks and
scripts as Phases 6–8, served by `scripts/native_stack.py` instead of Docker (README section 7.1 lists the differences).

**Prerequisites.** Gate 4 passed; the latest commit pushed to GitHub (the notebook clones it and records the
commit hash); about 9–11 h of Kaggle GPU quota left this week (Kaggle shows the remaining hours under *Settings*).

**Procedure.** Open `notebooks/kaggle_benchmark.ipynb` on Kaggle (*File → Import notebook*), then set
*Accelerator → GPU T4 x2*, *Internet → On*, and attach the `HF_TOKEN` secret. Edit only the Settings cell.

| Step | `RUN_MODE` | Start with | Approx. time | Produces |
|---|---|---|---|---|
| K0 | `"check"` | *Run All*, watch it | 20 min | one answer per mode in Arabic and English |
| K1 | `"base"` | *Save Version → Save & Run All (Commit)* | 3–4 h | everything Phase 6 lists |
| K2 | `"finetuned"` | *Save Version → Save & Run All (Commit)* | 3–4 h | everything Phase 7 lists |
| K3 | `"judge"` | *Save Version → Save & Run All (Commit)* | 1.5–2 h | Phase 8 outputs, human sheet, `before_after.md` |

Committed runs continue with the browser closed. Every run ends by stopping the stack and uploading `results/`
to the private repo `NAME/hams-rag-results`, also when it fails; the next run downloads it first, and the judge
resumes from its cache. Each run also writes `results/environment_<run>.json` (GPUs, driver, versions, commit).

The same commands work in any Linux terminal with two GPUs and no Docker:

```text
python tasks.py native-setup
python tasks.py pull-data pull-results public pull-models
python tasks.py evaluate --native --profile base --duration 60
python tasks.py evaluate --native --profile finetuned --duration 60
python tasks.py judge human-sheet report --native
python tasks.py push-results
```

> **Acceptance gate K.** K0 prints three answers with citations; after K3, the Phase 6, 7 and 8 output files
> exist, `results/environment_base.json` and `environment_finetuned.json` name the same GPUs and commit, and
> `results/before_after.md` exists. Latency targets are read as in gate 7 and reported as T4 figures.
> Then download the results on your laptop (`uv run tasks.py pull-results --hf-user NAME`) and continue with
> Phase 9.

---

## Phase 5 — L4 machine provisioning (1 h)

**Objective.** A GPU host that serves the stack in Docker and runs the benchmarks.

**Prerequisites.** Gate 4 passed; a Google Cloud project with L4 quota.

**Procedure.**

1. Create a `g2-standard-8` instance (1× NVIDIA L4, 8 vCPU, 32 GB RAM) with Ubuntu 22.04 and a 200 GB disk.
2. Install the NVIDIA driver, Docker Engine with the Compose plugin, and the NVIDIA Container Toolkit,
   following each vendor's official installation page. Then confirm that containers see the GPU:

   ```text
   docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
   ```
3. Install uv (Phase 1.1, Linux row), clone the repository and install the full stack:

   ```text
   git clone https://github.com/NAME/hams-rag.git
   cd hams-rag
   uv run tasks.py install              # runtime + ML extra + dev tools, exact versions from uv.lock
   ```
4. Set `HF_TOKEN` and `HF_USER` for the session (Appendix C), then fetch the dataset, the fine-tuned models and
   the public data:

   ```text
   uv run tasks.py pull-data pull-models public
   ```
5. Pin the container image versions you will benchmark with: uncomment and set `VLLM_TAG`, `TEI_TAG`
   (keep the `89-` prefix, which targets the L4's Ada architecture), `QDRANT_TAG` and `VALKEY_TAG` in both
   `.env.base` and `.env.finetuned`, and commit.
6. Run the environment report:

   ```text
   uv run tasks.py doctor
   ```

> **Acceptance gate 5.** `doctor` reports *torch CUDA: cuda=True*, the L4 under *NVIDIA GPU*, Docker and
> Compose present, and a *teacher-generated* dataset. If CUDA reports `False`, the driver is older than the
> locked torch build requires: update the driver, not torch.

---

## Phase 6 — Baseline evaluation, before fine-tuning (L4, 2–3 h)

**Objective.** The complete "before" measurement: identical pipeline, off-the-shelf models.

**Procedure.**

```text
uv run tasks.py evaluate --profile base
```

`evaluate` performs, in order: start the full stack with `.env.base` and wait until every container is healthy →
build the index → calibrate the reranker gate → restart the API → retrieval benchmark → generation benchmark
(`--judge none`, pass 1 of judging) → latency benchmark (in-process sweeps, then HTTP end to end) → concurrency
benchmark (1–16 users per mode, about 40 minutes).

In a second terminal, watch the GPU throughout and note the peak:

```text
nvidia-smi -l 5
```

To repeat a single stage, run its task, for example `uv run tasks.py bench-latency --profile base`.

**Outputs (in `results/`).** `retrieval_base.json` / `retrieval_report_base.md`, `generation_base.json`,
`generation_outputs_base.jsonl`, `latency_base.json` / `.md`, `concurrency_base.json` / `.md`.

> **Acceptance gate 6.** All the files above exist; peak GPU memory stays below 22 GB; Quick Search p95 is below
> 100 ms in `latency_base.md`.

---

## Phase 7 — Fine-tuned evaluation, after fine-tuning (L4, 2–3 h)

**Objective.** The "after" measurement with the same pipeline and the fine-tuned models.

**Procedure.**

```text
uv run tasks.py down evaluate --profile finetuned
```

**Outputs.** The same set of files as Phase 6 with the suffix `_finetuned`, plus `concurrency_report.json`
(the latest concurrency run, read by the before/after comparison).

> **Acceptance gate 7.** All targets met at p95 on the L4, read from `results/latency_finetuned.md`:
>
> | Target | Threshold |
> |---|---|
> | Quick Search | < 100 ms |
> | Smart AI Search, time to first token | < 1.5 s |
> | Smart AI Search, total | < 4 s |
> | Query rewrite | < 200 ms |
>
> A missed target is not a blocker for the next phase, but it must be investigated, logged in
> `results/optimization_log.md` (Phase 10) and explained in the README.

---

## Phase 8 — LLM-judge scoring (L4, 1–3 h)

**Objective.** Faithfulness, answer relevance, context precision/recall, ALCE citation precision/recall and
rewrite equivalence for both profiles.

**Background.** The judge (Mistral-Small-3.1-24B, INT4, a different model family from the Qwen3 generator to
limit self-preference bias) needs most of the L4, so it cannot run next to the serving stack. Phases 6–7 saved
every answer; this phase scores the saved answers with the stack stopped. Metric definitions are shared with the
live benchmark, so the numbers are identical to a one-pass run.

**Procedure.**

```text
uv run tasks.py judge
```

The task stops the stack, starts the `judge` container alone and waits for it to load, scores
`generation_outputs_base.jsonl` and `generation_outputs_finetuned.jsonl`, rewrites both generation reports with
the judge's identity and a timestamp, and stops the judge.

- **Interrupted?** Run the same command again. Progress is checkpointed after every example in
  `results/judge_cache_<profile>_llm.jsonl`, and the run resumes where it stopped.
- **Re-judge from scratch** (for example after changing the judge model): `uv run tasks.py judge --force`.
- **Try the judge on a few examples first:**
  `uv run tasks.py judge-up`, then
  `uv run python scripts/judge_outputs.py --profiles base --limit 5 --dry-run`, then `uv run tasks.py judge-down`.

**Outputs.** `generation_base.json`, `generation_finetuned.json` and their `.md` reports now include judge metrics;
the report header names the judge checkpoint.

> **Acceptance gate 8.** Both generation reports show `faithfulness`, `answer_relevance` and `citation_recall`
> for every bucket, and their header reads `judge: openai:hams-judge (RedHatAI/Mistral-Small-3.1-24B-…)`.

---

## Phase 9 — Human evaluation (2–3 h of rater time)

**Objective.** A human comparison of base and fine-tuned answers, which also validates the LLM judge.

**Procedure.**

1. Build the rating sheet (30 items × 2 systems, order randomised):

   ```text
   uv run tasks.py human-sheet
   ```
2. Send `human_eval/sheets/sheet.csv` to two raters. Keep `key.json` private: it maps the sheet's items back to
   the systems.
3. When both sheets return, score them:

   ```text
   uv run tasks.py human-score --sheets rater1.csv rater2.csv
   ```

**Outputs.** `results/human_eval.json` (per-criterion means for each system, inter-rater Cohen's κ).

> **Acceptance gate 9.** `human_eval.json` exists; κ is reported for every criterion. Where κ is below 0.4,
> say so in the README rather than averaging it away.

---

## Phase 10 — Analysis and reports (3–4 h)

**Objective.** The before/after table, the error analysis and the optimisation log.

**Procedure.**

1. Generate the comparison and the error-analysis candidates:

   ```text
   uv run tasks.py report
   ```
2. Open `results/error_analysis.md`. For every flagged example, read it, confirm the failure, and replace the
   *Root cause* and *Fix / status* placeholders with your findings. Re-running `report` later is safe: once root
   causes are written, fresh candidates go to `error_analysis.generated.md` and your file is left untouched.
3. Write the conclusion under the table in `results/before_after.md`: did fine-tuning improve retrieval, answers,
   latency, or a combination? Base it only on differences whose confidence interval excludes zero.
4. Complete `results/optimization_log.md` with every experiment O1–O18, **including those that did not help**,
   each with the measured before/after values and the decision taken.

**Outputs.** `before_after.md`, `before_finetuning_metrics.json`, `after_finetuning_metrics.json`,
`error_analysis.md` (hand-completed), `optimization_log.md` (complete).

> **Acceptance gate 10.** No placeholder text remains in `error_analysis.md`; the before/after conclusion is
> written; every optimisation has a measured outcome.

---

## Phase 11 — Documentation and demo video (2–3 h)

**Objective.** A README a reviewer can grade against, and a short video of the working system.

**Procedure.**

1. Fill README section 12 by **pasting** tables from the generated files in `results/`; never retype numbers.
   `uv run tasks.py report` also writes the combined `results/{retrieval,generation,latency,concurrency}_report.md`
   and the dataset counts in `DATASHEET.md` (`scripts/dataset_card.py`).
2. Check that `model_card.md`, `LICENSES.md` and the README header carry the measured values and the four
   Hugging Face links, and that the dataset in `data/` is the version the results were measured on
   (`python scripts/dataset_card.py --check`).
3. Record the demo (5–8 minutes) with the fine-tuned stack running (on an L4: `uv run tasks.py serve --profile
   ft_retrieval`, web UI at <http://localhost:8000>; on Kaggle: the native stack, `scripts/native_stack.py`). Show
   the three modes, Arabic, English and mixed queries, a multi-turn session, citations and latency. Put the link in
   the README header.
4. Commit and push.

> **Acceptance gate 11.** Every README table traces to a file in `results/`; the video link works for an
> anonymous viewer; all four model links resolve.

---

## Phase 12 — Submission rehearsal (30 min)

**Objective.** Proof that a reviewer can reproduce the project from the repository alone.

**Procedure.** On the L4 (or any clean machine), in a new folder:

```text
git clone https://github.com/NAME/hams-rag.git hams-rag-rehearsal
cd hams-rag-rehearsal
uv lock --check                      # the lock matches pyproject.toml
uv sync --frozen --extra ml
uv run tasks.py check smoke clean
git grep -nE "hf_[A-Za-z0-9]{30,}"   # Hugging Face token pattern: must print nothing
git status                           # must be clean
```

Then tag the submission:

```text
git tag -a v1.0 -m "Assessment submission"
git push origin main --tags
```

> **Acceptance gate 12.** Every command above succeeds in a fresh clone; no secret is in the history; the tag is
> pushed. The project is ready to submit.

---

## Appendix A — Task reference

Run `uv run tasks.py` for this list on any machine. Options: `--profile base|finetuned|mock` (default
`finetuned`), `--preset l4|t4|smoke`, `--api URL`, `--hf-user NAME`, `--judge none|heuristic|openai`, `--force`,
`--keep-judge`, `--all-results`, `--timeout SECONDS`, `--duration SECONDS`, `--native` (serve without Docker,
Path K), `--dry-run`. Several tasks run in order:
`uv run tasks.py index calibrate --profile base`.

| Group | Task | What it does |
|---|---|---|
| Setup | `doctor` | Checks Python, uv, git, Docker, Compose, GPU, ports, `HF_TOKEN`, Hub namespace, dataset |
| | `install` | `uv sync --frozen --extra ml` (GPU / training machine) |
| | `install-cpu` | `uv sync --frozen` (laptop, CI) |
| | `requirements` | Re-locks and regenerates `requirements.txt` and `requirements/base.txt` |
| | `set-hf-user` | Writes `--hf-user` into the configs, README and model card |
| | `native-setup` | No-Docker machines: vLLM 0.9.2 in its own Python 3.12 env + the Qdrant binary (Path K) |
| Quality | `test`, `lint`, `check` | pytest; ruff; both |
| Data | `data` | Template dataset (refuses to overwrite a teacher dataset without `--force`) |
| | `data-llm` | Teacher-generated dataset (`--teacher-url`, `--teacher-model`) |
| | `public` | MIRACL ar/en into `data/public` |
| | `pull-data`, `push-data` | Dataset from / to your private Hub repository |
| | `pull-results`, `push-results` | `results/` from / to the private repo `NAME/hams-rag-results` (between sessions) |
| Training | `train-embedder`, `train-reranker`, `train` | Retrieval fine-tuning (`--preset`) |
| | `sft`, `lora` | SFT data; generator + rewriter LoRA (`--preset`) |
| | `pull-models` | The four fine-tuned models into `./models` |
| Serving | `serve`, `serve-base`, `serve-cpu` | Start the stack and wait until healthy |
| | `down`, `status`, `restart-api` | Stop everything; container health; reload the API |
| | `index`, `calibrate`, `prepare` | Build the index; fit the gate; both + restart |
| | `demo-cpu` | Web UI on CPU stand-in models, no Docker |
| Benchmarks | `bench-retrieval`, `bench-generation`, `bench-latency`, `bench-concurrency`, `bench` | Individually or all four |
| | `evaluate` | `serve` + `prepare` + `bench` for one profile |
| Judge | `judge` | Stop stack → start judge → score both profiles → stop judge |
| | `judge-up`, `judge-run`, `judge-down` | The same, step by step |
| Reports | `human-sheet`, `human-score` | Human evaluation (rater sheet and scoring) |
| | `report` | Error analysis + before/after table |
| Local | `smoke` | Every stage on CPU with stand-in models |
| | `clean` | Index, caches and smoke artefacts (`--all-results`: generated reports too). Never deletes `optimization_log.md`, `error_analysis.md`, `human_eval.json` or `train_logs/` |

## Appendix B — Migration from the Makefile

| Before | Now |
|---|---|
| `curl -LsSf https://astral.sh/uv/install.sh \| sh` | Platform package manager (Phase 1.1) |
| `make install` / `make install-cpu` | `uv run tasks.py install` / `install-cpu` |
| `make smoke` / `make clean` / `make demo-cpu` | `uv run tasks.py smoke` / `clean` / `demo-cpu` |
| `make bench PROFILE=base` | `uv run tasks.py bench --profile base` |
| `make bench-latency PROFILE=finetuned` | `uv run tasks.py bench-latency --profile finetuned` |
| `make pull-models HF_USER=NAME` | `uv run tasks.py pull-models --hf-user NAME` |
| `make report` / `make requirements` | `uv run tasks.py report` / `requirements` |
| `sed -i "s/<hf-user>/NAME/" …` | `uv run tasks.py set-hf-user --hf-user NAME` |
| `HAMS_PROFILE=mock python scripts/x.py` | `uv run python scripts/x.py --profile mock` (scripts with a `--profile` option), or the matching task |
| `curl -F "files=@doc.pdf" …/v1/ingest` | `uv run python scripts/ingest.py --api http://localhost:8000 --path doc.pdf` |
| `curl -N …/v1/search -d '{…"stream":true}'` | `uv run python scripts/infer.py --api http://localhost:8000 --mode smart_ai_search --stream --query "…"` |
| `cp results/concurrency_report.json results/concurrency_base.json` | Done automatically by `bench-concurrency` |
| `source .venv/bin/activate` | Not needed with `uv run`. If preferred: `.venv\Scripts\activate` (Windows) or `source .venv/bin/activate` |

## Appendix C — Environment variables per operating system

Only two variables are needed: `HF_TOKEN` (your Hugging Face token) and, optionally, `HF_USER` (saves typing
`--hf-user`). Set them for the current terminal:

| Shell | Command |
|---|---|
| Windows PowerShell | `$env:HF_TOKEN = "hf_..."` |
| Windows Command Prompt | `set HF_TOKEN=hf_...` |
| macOS / Linux | `export HF_TOKEN=hf_...` |

To make them permanent: Windows `setx HF_TOKEN hf_...` (applies to new terminals); macOS/Linux add the `export`
line to `~/.zshrc` or `~/.bashrc`. Docker Compose reads `HF_TOKEN` from the environment, which takes precedence
over the empty value in the `.env.*` files.

## Appendix D — Troubleshooting

| Symptom | Cause and remedy |
|---|---|
| `doctor`: *torch CUDA cuda=False* on the L4 | NVIDIA driver older than the locked CUDA build. Update the driver; do not change torch. |
| `serve` fails with *container … is unhealthy* | A model failed to load. Inspect with `docker compose logs vllm-gen` (or `tei-embed`, `judge`, …); typical causes are a gated model without `HF_TOKEN`, a wrong `GEN_MODEL`, or memory. Raise `--timeout` only if the logs show a slow first download. |
| Port already in use | `uv run tasks.py doctor` lists busy ports; stop the other process or `uv run tasks.py down`. |
| Judge runs out of GPU memory | The stack is still running: `uv run tasks.py down`, then `judge`. Otherwise add `JUDGE_EXTRA_FLAGS=--max-model-len 6144` to `.env.finetuned`. |
| Judge rejects the request format | Some vLLM versions need the vision encoder disabled for text-only use: add the line `JUDGE_EXTRA_FLAGS=--limit-mm-per-prompt '{"image":0}'` to `.env.finetuned` (keep the single quotes). |
| Generator LoRA fails to load | Adapter and base model sizes differ (Phase 4 note): align `GEN_MODEL` and `configs/profiles/base.yaml`. |
| Arabic shows as `?` or boxes on Windows | Use Windows Terminal (default on Windows 11). The scripts already write UTF-8. |
| `data` refuses to run | `data/` holds the teacher dataset; regenerating template data would overwrite it. Use `--force` only if that is intended. |
| `--native`: a service is *not healthy* | `python tasks.py status --native` lists every process and its log in `.native/logs/`. A vLLM log ending in *CUDA out of memory* on GPU 1: lower `HAMS_NATIVE_REWRITE_UTIL` (default 0.40). |
| `--native`: judge out of memory | Something still holds a GPU: `python tasks.py down --native`, check `nvidia-smi`, rerun. Or set `HAMS_NATIVE_JUDGE_MAX_LEN=6144`. |
| `--native`: `vLLM not found` | Run `python tasks.py native-setup` in this session (`/tmp` is cleared between Kaggle sessions). |
| Kaggle: *Read-only file system* | The project must run from `/kaggle/working`, not `/kaggle/input`; cell 1 copies it. |
| `uv sync --frozen` reports the lock is out of date | `pyproject.toml` was edited without re-locking. Follow Appendix E. |

## Appendix E — Changing dependencies

```text
uv add some-package                    # runtime dependency
uv add --optional ml some-ml-package   # training-only dependency
uv add --dev some-tool                 # development tool
uv run tasks.py requirements           # re-lock + regenerate the requirements*.txt mirrors
uv run tasks.py check smoke            # prove nothing broke
git add pyproject.toml uv.lock requirements.txt requirements/
git commit -m "deps: add some-package"
```

The `ml` extra has upper bounds on purpose: they are the API generations the training scripts were written
against. Raise a bound only after `--preset smoke` passes for every training script on the new version.
