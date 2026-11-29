#!/usr/bin/env python
"""Hams RAG task runner: one command set for Windows, macOS and Linux (replaces the Makefile).

    uv run tasks.py                              list every task
    uv run tasks.py doctor                       check this machine
    uv run tasks.py smoke                        whole pipeline on CPU with stand-in models
    uv run tasks.py evaluate --profile base      start the stack, index, calibrate, benchmark
    uv run tasks.py judge                        add LLM-judge metrics (stops the stack first)
    uv run tasks.py index calibrate --profile finetuned     several tasks run in order
    uv run tasks.py bench --profile base --dry-run          print the commands without running them
    python tasks.py evaluate --native --profile base         no Docker (Kaggle 2x T4): scripts/native_stack.py

Standard library only. Python commands run in the project environment (the .venv that uv manages,
or the interpreter that already has the dependencies, e.g. on Kaggle/Colab), environment variables are
set in-process, and files are handled with pathlib/shutil, so no shell, `make`, `sed` or `VAR=value`
syntax is needed on any platform.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shlex
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PROFILES = ("base", "finetuned", "mock")
HUB_REPOS = ("hams-bge-m3-ft", "hams-reranker-ft", "hams-qwen3-rag-lora", "hams-rewriter-lora")
# results/ files written by hand (or slow to recreate) that `clean` never deletes
PROTECTED_RESULTS = {".gitkeep", "optimization_log.md", "error_analysis.md", "human_eval.json"}
PROTECTED_RESULT_DIRS = {"train_logs"}
COMPOSE_PROFILES = ("cpu", "full", "judge")
# tasks whose behaviour depends on --profile (the banner shows it only for these)
PROFILE_TASKS = {"serve", "index", "calibrate", "prepare", "bench", "bench-retrieval", "bench-generation",
                 "bench-latency", "bench-concurrency", "evaluate", "restart-api"}


class TaskError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------- helpers
def _quote(cmd: list[str]) -> str:
    return subprocess.list2cmdline(cmd) if os.name == "nt" else shlex.join(cmd)


def _python() -> list[str]:
    """Interpreter for project scripts.

    Inside a virtual environment (``uv run tasks.py``) or where the dependencies are already installed
    (Kaggle/Colab ``--system`` installs), use the current interpreter; otherwise go through ``uv run``.
    """
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    if in_venv or importlib.util.find_spec("tantivy") is not None or not shutil.which("uv"):
        return [sys.executable]
    return ["uv", "run", "--frozen", "python"]


def _native_stack():
    """scripts/native_stack.py as a module (standard library only, like this file)."""
    spec = importlib.util.spec_from_file_location("native_stack", ROOT / "scripts" / "native_stack.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Runner:
    def __init__(self, opts: argparse.Namespace):
        self.o = opts
        self._native_env: dict[str, str] | None = None

    # -- process execution ---------------------------------------------------------------------
    def run(self, cmd: list[str], env: dict[str, str] | None = None, check: bool = True) -> int:
        shown = " ".join(f"{k}={v}" for k, v in (env or {}).items())
        print(f"\n  > {(shown + ' ') if shown else ''}{_quote(cmd)}", flush=True)
        if self.o.dry_run:
            return 0
        exe = shutil.which(cmd[0]) or cmd[0]
        full_env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", **(env or {})}
        try:
            code = subprocess.call([exe, *cmd[1:]], cwd=ROOT, env=full_env)
        except FileNotFoundError as e:
            raise TaskError(f"'{cmd[0]}' is not installed or not on PATH (run: uv run tasks.py doctor)") from e
        if check and code != 0:
            raise TaskError(f"command failed with exit code {code}: {_quote(cmd)}")
        return code

    def py(self, *args: str, env: dict[str, str] | None = None, check: bool = True) -> int:
        if self.o.native:   # native stack: localhost URLs, in-process FP16 models on the app GPU
            env = {**self.native_env(), **(env or {})}
        return self.run([*_python(), *args], env=env, check=check)

    def native_env(self) -> dict[str, str]:
        if self._native_env is None:
            self._native_env = _native_stack().native_env(self.profile)
        return self._native_env

    def stack(self, command: str, profile: str | None = None) -> int:
        """scripts/native_stack.py <command> (the Docker-free equivalent of `docker compose ...`)."""
        return self.run([*_python(), "scripts/native_stack.py", command, "--profile", profile or self.profile])

    def compose(self, *args: str, env_file: str | None = None, env: dict[str, str] | None = None) -> int:
        cmd = ["docker", "compose"]
        if env_file:
            if not (ROOT / env_file).exists():
                raise TaskError(f"{env_file} not found")
            cmd += ["--env-file", env_file]
        return self.run([*cmd, *args], env=env)

    # -- options ----------------------------------------------------------------------------------
    @property
    def profile(self) -> str:
        return self.o.profile

    def serving_profile(self) -> str:
        if self.profile not in ("base", "finetuned"):
            raise TaskError(f"this task needs --profile base or --profile finetuned (got '{self.profile}')")
        return self.profile

    def hf_user(self) -> str:
        user = self.o.hf_user or os.environ.get("HF_USER", "")
        if not user:
            raise TaskError("Hugging Face user name missing: add --hf-user YOUR_NAME (or set HF_USER)")
        return user

    # -- HTTP ---------------------------------------------------------------------------------------
    @staticmethod
    def healthy(url: str, timeout: float = 3) -> bool:
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return r.status == 200
        except Exception:
            return False

    def wait_http(self, url: str, seconds: float, what: str) -> None:
        if self.o.dry_run:
            return
        deadline = time.monotonic() + seconds
        while not self.healthy(url):
            if time.monotonic() > deadline:
                where = "python scripts/native_stack.py status" if self.o.native else "docker compose logs"
                raise TaskError(f"{what} not healthy at {url} after {seconds:.0f}s (see: {where})")
            time.sleep(3)
        print(f"  {what} is healthy ({url})")


TASKS: dict[str, tuple[str, str, Callable[[Runner], None]]] = {}


def task(group: str, help_text: str):
    def deco(fn: Callable[[Runner], None]):
        TASKS[fn.__name__.replace("_", "-")] = (group, help_text, fn)
        return fn
    return deco


# ============================================================================================ setup
@task("Setup", "check tools, GPU, ports, tokens and data on this machine")
def doctor(r: Runner) -> None:
    fails = 0

    def line(status: str, name: str, detail: str) -> None:
        nonlocal fails
        fails += status == "FAIL"
        print(f"  [{status:<4}] {name:<26} {detail}")

    def version(cmd: list[str]) -> str | None:
        exe = shutil.which(cmd[0])
        if not exe:
            return None
        try:
            out = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, timeout=20)
            return (out.stdout or out.stderr).strip().splitlines()[0] if out.returncode == 0 else None
        except Exception:
            return None

    print(f"\n  Hams RAG doctor - {platform.system()} {platform.release()} ({platform.machine()})\n")
    v = sys.version_info
    line("OK" if (3, 11) <= v[:2] <= (3, 12) else "WARN", "Python (task runner)",
         f"{platform.python_version()} at {sys.executable}" + ("" if (3, 11) <= v[:2] <= (3, 12)
                                                              else "  (project uses 3.11-3.12: run via `uv run`)"))
    uv = version(["uv", "--version"])
    line("OK" if uv else "FAIL", "uv", uv or "missing: see RUNBOOK.md, section 1.2")
    git = version(["git", "--version"])
    line("OK" if git else "WARN", "git", git or "missing (needed to version the repository)")
    venv = ROOT / ".venv"
    line("OK" if venv.exists() else "WARN", "project environment",
         ".venv present" if venv.exists() else "not created yet: uv run tasks.py install-cpu")
    for mod, why in (("tantivy", "runtime"), ("torch", "ml extra (GPU / training machines)")):
        found = importlib.util.find_spec(mod) is not None
        line("OK" if found else ("WARN" if mod == "torch" else "FAIL"), f"package {mod}",
             "installed" if found else f"not installed ({why})")
    if importlib.util.find_spec("torch") is not None:
        try:
            out = subprocess.run([sys.executable, "-c", "import torch;print(torch.__version__, torch.cuda.is_available())"],
                                 capture_output=True, text=True, timeout=120).stdout.split()
            ok = len(out) == 2 and out[1] == "True"
            line("OK" if ok else "WARN", "torch CUDA", f"torch {out[0]}, cuda={out[1]}" if len(out) == 2 else "could not query")
        except Exception:
            line("WARN", "torch CUDA", "could not query")
    docker = version(["docker", "--version"])
    line("OK" if docker else "WARN", "docker", docker or "missing (needed for the serving stack)")
    compose = version(["docker", "compose", "version", "--short"]) if docker else None
    line("OK" if compose else "WARN", "docker compose", f"v{compose}" if compose else "missing (Compose v2 plugin)")
    if r.o.native or not docker:
        ns = _native_stack()
        has_vllm = (ns.VLLM_ENV / "bin" / "vllm").exists() or shutil.which("vllm") is not None
        line("OK" if has_vllm else "INFO", "native: vLLM", f"{ns.VLLM_ENV}" if has_vllm
             else "not installed (no-Docker serving: python tasks.py native-setup)")
        has_qdrant = (ns.QDRANT_DIR / "qdrant").exists()
        line("OK" if has_qdrant else "INFO", "native: Qdrant binary", str(ns.QDRANT_DIR / "qdrant") if has_qdrant
             else "not installed (python tasks.py native-setup)")
    gpu = version(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    line("OK" if gpu else "INFO", "NVIDIA GPU", gpu or "none (fine for laptop / CI; benchmarks need the L4)")
    busy = []
    for port in (8000, 8001, 8002, 8003, 8081, 8082, 6333, 6379):
        with socket.socket() as s:
            s.settimeout(0.3)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                busy.append(str(port))
    line("INFO", "ports in use", ", ".join(busy) if busy else "none of 8000-8003, 8081-8082, 6333, 6379")
    token = os.environ.get("HF_TOKEN") or any(
        ln.startswith("HF_TOKEN=") and ln.strip() != "HF_TOKEN="
        for f in (".env.base", ".env.finetuned") if (ROOT / f).exists()
        for ln in (ROOT / f).read_text(encoding="utf-8").splitlines())
    line("OK" if token else "WARN", "HF_TOKEN", "set" if token else "not set (env or .env.base/.env.finetuned)")
    placeholder = [p for p in ("configs/training_config.yaml", "configs/profiles/finetuned.yaml")
                   if "<hf-user>" in (ROOT / p).read_text(encoding="utf-8")]
    line("WARN" if placeholder else "OK", "Hub namespace",
         "still <hf-user>: uv run tasks.py set-hf-user --hf-user NAME" if placeholder else "set")
    mf = ROOT / "data" / "splits" / "manifest.json"
    if mf.exists():
        m = json.loads(mf.read_text(encoding="utf-8"))
        kind = "teacher-generated" if m.get("llm") != "none" else "template (CI / smoke)"
        line("OK", "dataset", f"{kind}; {len(m.get('files', {}))} files hashed")
    else:
        line("WARN", "dataset", "data/splits/manifest.json missing: uv run tasks.py data")
    print(f"\n  {'All required checks passed.' if not fails else f'{fails} required check(s) failed.'}\n")
    if fails:
        raise TaskError("doctor found problems")


@task("Setup", "GPU / training machine: runtime + ML extra + dev tools, exact versions from uv.lock")
def install(r: Runner) -> None:
    r.run(["uv", "sync", "--frozen", "--extra", "ml"])


@task("Setup", "laptop / CI: runtime + dev tools (no torch)")
def install_cpu(r: Runner) -> None:
    r.run(["uv", "sync", "--frozen"])


@task("Setup", "re-lock after editing dependencies and regenerate the pip mirrors (requirements*.txt)")
def requirements(r: Runner) -> None:
    r.run(["uv", "lock"])
    header = "# GENERATED from uv.lock - do not edit. Regenerate: uv run tasks.py requirements\n"
    base = ["uv", "export", "--frozen", "--format", "requirements-txt", "--no-hashes", "--no-dev",
            "--no-emit-project", "-q"]
    for target, extra in (("requirements.txt", ["--extra", "ml"]), ("requirements/base.txt", [])):
        print(f"\n  > {_quote(base + extra)}  -> {target}")
        if r.o.dry_run:
            continue
        out = subprocess.run([shutil.which("uv") or "uv", *base[1:], *extra], cwd=ROOT, capture_output=True,
                             text=True, encoding="utf-8")
        if out.returncode:
            raise TaskError(out.stderr.strip())
        (ROOT / target).write_text(header + out.stdout, encoding="utf-8")


@task("Setup", "write your Hugging Face user name into the configs and README (--hf-user NAME)")
def set_hf_user(r: Runner) -> None:
    user = r.hf_user()
    for rel in ("configs/training_config.yaml", "configs/profiles/finetuned.yaml", "README.md", "model_card.md"):
        p = ROOT / rel
        text = p.read_text(encoding="utf-8")
        n = text.count("<hf-user>")
        if n:
            print(f"  {rel}: {n} placeholder(s) -> {user}")
            if not r.o.dry_run:
                p.write_text(text.replace("<hf-user>", user), encoding="utf-8")


# ========================================================================================== quality
@task("Quality", "unit tests (CPU, no network)")
def test(r: Runner) -> None:
    r.py("-m", "pytest", "-q")


@task("Quality", "static checks (ruff)")
def lint(r: Runner) -> None:
    r.py("-m", "ruff", "check", "hams_rag", "scripts", "tests", "human_eval", "demo", "tasks.py")


@task("Quality", "lint + test")
def check(r: Runner) -> None:
    lint(r)
    test(r)


# ============================================================================================= data
def _dataset_mode() -> str | None:
    mf = ROOT / "data" / "splits" / "manifest.json"
    return json.loads(mf.read_text(encoding="utf-8")).get("llm") if mf.exists() else None


@task("Data", "template dataset, no LLM (seconds); refuses to overwrite a teacher dataset without --force")
def data(r: Runner) -> None:
    if _dataset_mode() not in (None, "none") and not r.o.force:
        raise TaskError("data/ holds a teacher-generated dataset; regenerating template data would overwrite it. "
                        "Use --force if that is really intended.")
    r.py("scripts/prepare_data.py", "--llm", "none")


@task("Data", "full synthetic dataset with a teacher LLM (--teacher-url, --teacher-model)")
def data_llm(r: Runner) -> None:
    r.py("scripts/prepare_data.py", "--llm", "openai", "--teacher-url", r.o.teacher_url,
         "--teacher-model", r.o.teacher_model, "--expand-topics", "80", "--llm-prose")


@task("Data", "download MIRACL ar/en (Apache-2.0) into data/public")
def public(r: Runner) -> None:
    r.py("scripts/download_public_data.py")


@task("Data", "download the dataset from your private Hub repo into data/ (--hf-user)")
def pull_data(r: Runner) -> None:
    r.py("scripts/hub.py", "pull-data", "--hf-user", r.hf_user())


@task("Data", "download benchmark results from your private Hub results repo into results/ (--hf-user)")
def pull_results(r: Runner) -> None:
    r.py("scripts/hub.py", "pull-results", "--hf-user", r.hf_user())


@task("Data", "upload results/ to your private Hub results repo, to continue in another session (--hf-user)")
def push_results(r: Runner) -> None:
    r.py("scripts/hub.py", "push-results", "--hf-user", r.hf_user())


@task("Data", "upload data/ to your private Hub dataset repo (--hf-user)")
def push_data(r: Runner) -> None:
    r.py("scripts/hub.py", "push-data", "--hf-user", r.hf_user())


# ========================================================================================= training
@task("Training", "fine-tune BGE-M3 (--preset l4|t4|smoke)")
def train_embedder(r: Runner) -> None:
    r.py("scripts/train_embeddings.py", "--preset", r.o.preset, "--push", "--eval-base")


@task("Training", "fine-tune the reranker (--preset)")
def train_reranker(r: Runner) -> None:
    r.py("scripts/train_reranker.py", "--preset", r.o.preset, "--push")


@task("Training", "train-embedder + train-reranker")
def train(r: Runner) -> None:
    train_embedder(r)
    train_reranker(r)


@task("Training", "build RAFT-style SFT data with the fine-tuned retrieval")
def sft(r: Runner) -> None:
    r.py("scripts/build_sft_data.py", "--profile", "finetuned")


@task("Training", "generator LoRA + rewriter LoRA (--preset)")
def lora(r: Runner) -> None:
    r.py("scripts/train_lora.py", "--task", "generator", "--preset", r.o.preset, "--push")
    r.py("scripts/train_lora.py", "--task", "rewriter", "--preset", r.o.preset, "--push")


@task("Training", "download the four models' training reports (training_info.json) into results/train_logs (--hf-user)")
def pull_train_logs(r: Runner) -> None:
    r.py("scripts/hub.py", "pull-train-logs", "--hf-user", r.hf_user())


@task("Training", "download the four fine-tuned models from the Hub into ./models (--hf-user)")
def pull_models(r: Runner) -> None:
    r.py("scripts/hub.py", "pull-models", "--hf-user", r.hf_user())


@task("Training", "merge both LoRA adapters into FP16 weights (native T4 serving; vLLM's LoRA kernels need Ampere+)")
def merge_lora(r: Runner) -> None:
    for name in ("hams-qwen3-rag-lora", "hams-rewriter-lora"):
        r.py("scripts/merge_lora.py", "--adapter", f"models/{name}/final", "--out", f"models/{name}/merged")


# ========================================================================================== serving
def _up(r: Runner, env_file: str | None, profile: str, env: dict[str, str] | None = None) -> None:
    r.compose("--profile", profile, "up", "-d", "--build", "--wait", "--wait-timeout", str(r.o.timeout),
              env_file=env_file, env=env)


def _native_up(r: Runner, profile: str) -> None:
    r.stack("up", profile)
    r.stack("api", profile)


@task("Setup", "no-Docker machines (Kaggle/Colab): vLLM in its own Python 3.12 env + the Qdrant binary")
def native_setup(r: Runner) -> None:
    r.stack("setup")


@task("Serving", "start the full GPU stack for --profile base|finetuned and wait until healthy")
def serve(r: Runner) -> None:
    if r.o.native:
        if r.profile == "mock":
            _native_up(r, "mock")
            return
        _native_up(r, r.serving_profile())
        return
    _up(r, f".env.{r.serving_profile()}", "full")


@task("Serving", "full stack with base models (same as: serve --profile base)")
def serve_base(r: Runner) -> None:
    if r.o.native:
        _native_up(r, "base")
        return
    _up(r, ".env.base", "full")


@task("Serving", "Quick Search only (CPU): API + Qdrant + Valkey")
def serve_cpu(r: Runner) -> None:
    if r.o.native:
        _native_up(r, "mock")
        return
    _up(r, ".env.base", "cpu", env={"AI_MODES_ENABLED": "false"})


@task("Serving", "stop every container of the project (keeps volumes and the index)")
def down(r: Runner) -> None:
    if r.o.native:
        r.stack("down")
        return
    args = [a for p in COMPOSE_PROFILES for a in ("--profile", p)]
    r.compose(*args, "down", env_file=".env.base")


@task("Serving", "show containers and their health")
def status(r: Runner) -> None:
    if r.o.native:
        r.stack("status")
        return
    args = [a for p in COMPOSE_PROFILES for a in ("--profile", p)]
    r.compose(*args, "ps", env_file=".env.base")


@task("Serving", "restart the API container (reloads index + calibration) and wait for /health")
def restart_api(r: Runner) -> None:
    if r.o.native:
        r.stack("api")
        return
    r.compose("restart", "api", env_file=".env.base")
    r.wait_http(f"{r.o.api}/health", 180, "API")


@task("Serving", "build the chunk store, BM25 and dense index for --profile")
def index(r: Runner) -> None:
    r.py("scripts/build_index.py", "--profile", r.profile, env={"HAMS_PROFILE": r.profile})


@task("Serving", "fit the reranker abstention threshold for --profile")
def calibrate(r: Runner) -> None:
    r.py("scripts/calibrate_reranker.py", "--profile", r.profile, env={"HAMS_PROFILE": r.profile})


@task("Serving", "index + calibrate + restart-api (after the stack is up)")
def prepare(r: Runner) -> None:
    index(r)
    calibrate(r)
    restart_api(r)


@task("Serving", "web demo on CPU stand-in models, no GPU or Docker: http://localhost:8000")
def demo_cpu(r: Runner) -> None:
    r.py("scripts/build_index.py", env={"HAMS_PROFILE": "mock"})
    r.py("demo/app.py", env={"HAMS_PROFILE": "mock"})


# ======================================================================================= benchmarks
def _json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _resumed(r: Runner, stage: str, *files: str, has_keys: tuple[str, ...] = ()) -> bool:
    """--resume: skip a benchmark stage whose complete results for this profile already exist (e.g. pulled
    from the Hub after a run that failed later), so a retry only pays for what is missing."""
    if not r.o.resume:
        return False
    paths = [RESULTS / f for f in files]
    if not all(p.exists() for p in paths):
        return False
    if has_keys:
        data = json.loads(paths[0].read_text(encoding="utf-8"))
        if not all(any(k == key or k.startswith(key) for k in data) for key in has_keys):
            return False
    print(f"  {stage}: --resume, complete results present ({', '.join(files)}): skipped")
    return True


@task("Benchmarks", "Recall/MRR/nDCG per bucket and slice for --profile")
def bench_retrieval(r: Runner) -> None:
    if _resumed(r, "bench-retrieval", f"retrieval_{r.profile}.json"):
        return
    r.py("scripts/benchmark_retrieval.py", "--profile", r.profile, env={"HAMS_PROFILE": r.profile})


@task("Benchmarks", "answer quality for --profile (--judge none|heuristic|openai; default none = two-pass)")
def bench_generation(r: Runner) -> None:
    if _resumed(r, "bench-generation", f"generation_{r.profile}.json", f"generation_outputs_{r.profile}.jsonl"):
        return
    r.py("scripts/benchmark_generation.py", "--profile", r.profile, "--judge", r.o.judge,
         env={"HAMS_PROFILE": r.profile})


@task("Benchmarks", "per-stage latency in-process (with scaling sweeps) and over HTTP when the API is up")
def bench_latency(r: Runner) -> None:
    out = f"results/latency_{r.profile}.json"
    done = _json(RESULTS / f"latency_{r.profile}.json") if r.o.resume else {}
    all_modes = ["quick_search", "smart_ai_search", "interactive"]
    if "corpus_scaling" in done and "quick_search@inprocess" in done:
        print("  bench-latency (in-process): --resume, complete results present: skipped")
    else:
        extra = ["--sweep-topk", "--corpus-sizes", "1000", "10000", "100000"]
        distractors = ROOT / "data" / "public" / "miracl_ar_train.jsonl"
        if distractors.exists():
            extra += ["--distractors", "data/public/miracl_ar_train.jsonl"]
        else:
            print("  note: data/public missing (uv run tasks.py public); corpus scaling uses synthetic distractors")
        r.py("scripts/benchmark_latency.py", "--profile", r.profile, "--modes", *all_modes, *extra, "--out", out,
             env={"HAMS_PROFILE": r.profile})
    # HTTP results count only if measured without the answer/rewrite caches (Quick Search has no cache)
    http = [m for m in all_modes
            if not (f"{m}@http" in done and (m == "quick_search" or done[f"{m}@http"].get("no_cache")))]
    if not http:
        print("  bench-latency (HTTP): --resume, complete results present: skipped")
    elif r.o.dry_run or r.healthy(f"{r.o.api}/health"):
        r.py("scripts/benchmark_latency.py", "--api", r.o.api, "--modes", *http, "--out", out)
    else:
        print(f"  note: API not reachable at {r.o.api}; HTTP end-to-end latency skipped")


@task("Benchmarks", "1-16 concurrent users per mode against --api; copies the report to concurrency_<profile>.*")
def bench_concurrency(r: Runner) -> None:
    if _resumed(r, "bench-concurrency", f"concurrency_{r.profile}.json", has_keys=("no_cache",)) \
            and _json(RESULTS / f"concurrency_{r.profile}.json").get("no_cache"):
        return
    r.wait_http(f"{r.o.api}/health", 10, "API")
    r.py("scripts/benchmark_concurrency.py", "--api", r.o.api, "--duration", str(r.o.duration))
    if not r.o.dry_run:
        for ext in (".json", ".md"):
            src = RESULTS / f"concurrency_report{ext}"
            if src.exists():
                shutil.copyfile(src, RESULTS / f"concurrency_{r.profile}{ext}")
                print(f"  copied {src.name} -> concurrency_{r.profile}{ext}")


@task("Benchmarks", "retrieval + generation + latency + concurrency for --profile")
def bench(r: Runner) -> None:
    bench_retrieval(r)
    bench_generation(r)
    bench_latency(r)
    bench_concurrency(r)


@task("Benchmarks", "serve + prepare + bench for --profile (one whole before/after leg)")
def evaluate(r: Runner) -> None:
    serve(r)
    prepare(r)
    bench(r)


@task("Judge", "start the judge container alone and wait until it is healthy")
def judge_up(r: Runner) -> None:
    if r.o.native:
        r.stack("judge-up")
        return
    _up(r, ".env.finetuned", "judge")


@task("Judge", "score saved outputs of base + finetuned with the running judge (resumable)")
def judge_run(r: Runner) -> None:
    profiles = [p for p in ("base", "finetuned") if (RESULTS / f"generation_outputs_{p}.jsonl").exists()]
    if not profiles and not r.o.dry_run:
        raise TaskError("no results/generation_outputs_<profile>.jsonl yet: run bench-generation first")
    r.py("scripts/judge_outputs.py", "--profiles", *(profiles or ["base", "finetuned"]),
         *(["--fresh"] if r.o.force else []))


@task("Judge", "stop the judge container")
def judge_down(r: Runner) -> None:
    if r.o.native:
        r.stack("judge-down")
        return
    r.compose("--profile", "judge", "down", env_file=".env.finetuned")


@task("Judge", "full pass 2: stop the stack, start the judge, judge both profiles, stop the judge")
def judge(r: Runner) -> None:
    down(r)
    judge_up(r)
    try:
        judge_run(r)
    finally:
        if not r.o.keep_judge:
            judge_down(r)


@task("Reports", "blinded human-evaluation sheet (base vs finetuned) in human_eval/sheets/")
def human_sheet(r: Runner) -> None:
    r.py("human_eval/make_sheet.py", "--before", "base", "--after", "finetuned")


@task("Reports", "score filled rater sheets (--sheets rater1.csv rater2.csv)")
def human_score(r: Runner) -> None:
    if not r.o.sheets:
        raise TaskError("pass the filled sheets: --sheets rater1.csv rater2.csv")
    r.py("human_eval/score.py", "--sheets", *r.o.sheets)


@task("Reports", "error analysis + before/after table (after both profiles are benchmarked and judged)")
def report(r: Runner) -> None:
    r.py("scripts/error_analysis.py", "--profiles", "base", "finetuned")
    r.py("scripts/compare_before_after.py", "--before", "base", "--after", "finetuned")


# ============================================================================================ local
@task("Local", "CPU end-to-end check of every stage with deterministic stand-in models (minutes)")
def smoke(r: Runner) -> None:
    mock = {"HAMS_PROFILE": "mock"}
    if _dataset_mode() in (None, "none") or r.o.force:
        r.py("scripts/prepare_data.py", "--llm", "none")
    else:
        print("  teacher dataset detected in data/: smoke runs on it and does not regenerate it")
    r.py("scripts/build_index.py", env=mock)
    r.py("scripts/benchmark_retrieval.py", "--profile", "mock", env=mock)
    r.py("scripts/benchmark_generation.py", "--profile", "mock", "--judge", "none", env=mock)
    r.py("scripts/judge_outputs.py", "--profiles", "mock", "--judge", "heuristic", "--fresh", env=mock)
    r.py("scripts/benchmark_latency.py", "--profile", "mock", "--modes", "quick_search", "smart_ai_search",
         "interactive", "--iterations", "1", "--out", "results/latency_mock.json", env=mock)
    test(r)
    print("\n  Smoke passed. Remove its artefacts with: uv run tasks.py clean")


@task("Local", "remove index, caches and smoke artefacts (--all-results also removes generated reports)")
def clean(r: Runner) -> None:
    targets: list[Path] = [ROOT / "data" / "prep_index", ROOT / ".pytest_cache", ROOT / ".ruff_cache"]
    targets += [p for p in (ROOT / "data" / "index").glob("*") if p.name != ".gitkeep"]
    if RESULTS.exists():
        for p in RESULTS.iterdir():
            if p.name in PROTECTED_RESULTS or p.name in PROTECTED_RESULT_DIRS:
                continue
            if r.o.all_results or "mock" in p.name:
                targets.append(p)
    for p in targets:
        if not p.exists():
            continue
        print(f"  remove {p.relative_to(ROOT)}")
        if not r.o.dry_run:
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    print(f"  kept: results/{{{', '.join(sorted(PROTECTED_RESULTS | PROTECTED_RESULT_DIRS))}}}")


# ============================================================================================== cli
def _listing() -> str:
    groups: dict[str, list[str]] = {}
    for name, (group, help_text, _) in TASKS.items():
        groups.setdefault(group, []).append(f"    {name:<19} {help_text}")
    body = "\n".join(f"\n  {g}\n" + "\n".join(lines) for g, lines in groups.items())
    return f"usage: uv run tasks.py TASK [TASK ...] [options]\n{body}\n\n  Options: uv run tasks.py --help\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="uv run tasks.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tasks", nargs="*", metavar="TASK", help="one or more tasks, run in order")
    ap.add_argument("--profile", choices=PROFILES, default=os.environ.get("HAMS_TASK_PROFILE", "finetuned"),
                    help="model profile (default: finetuned)")
    ap.add_argument("--preset", default="l4", help="training preset: l4 | t4 | smoke (default: l4)")
    ap.add_argument("--api", default="http://localhost:8000", help="running API for HTTP benchmarks")
    ap.add_argument("--hf-user", default=None, help="Hugging Face user or organisation (or env HF_USER)")
    ap.add_argument("--judge", choices=["none", "heuristic", "openai"], default="none",
                    help="judge for bench-generation (default: none, then the `judge` task)")
    ap.add_argument("--teacher-url", default="http://localhost:8000/v1")
    ap.add_argument("--teacher-model", default="Qwen/Qwen3-32B-AWQ")
    ap.add_argument("--sheets", nargs="+", default=None, help="filled rater sheets for human-score")
    ap.add_argument("--duration", type=int, default=120,
                    help="bench-concurrency: seconds per load level and mode (default 120; 60 halves the run)")
    ap.add_argument("--timeout", type=int, default=2400, help="seconds to wait for containers to be healthy")
    ap.add_argument("--force", action="store_true", help="data: overwrite a teacher dataset; judge-run: re-judge all")
    ap.add_argument("--resume", action="store_true",
                    help="bench/evaluate: skip benchmark stages whose results for --profile already exist")
    ap.add_argument("--keep-judge", action="store_true", help="judge: leave the judge container running")
    ap.add_argument("--native", action="store_true", default=os.environ.get("HAMS_NATIVE") == "1",
                    help="serve without Docker (Kaggle/Colab 2x T4): scripts/native_stack.py; or env HAMS_NATIVE=1")
    ap.add_argument("--all-results", action="store_true", help="clean: also remove generated benchmark reports")
    ap.add_argument("-n", "--dry-run", action="store_true", help="print the commands without running them")
    opts = ap.parse_args(argv)

    if not opts.tasks:
        print(_listing())
        return 0
    unknown = [t for t in opts.tasks if t not in TASKS]
    if unknown:
        print(f"unknown task(s): {', '.join(unknown)}\n\n{_listing()}", file=sys.stderr)
        return 2

    os.chdir(ROOT)
    runner = Runner(opts)
    for name in opts.tasks:
        t0 = time.perf_counter()
        print(f"\n=== {name}" + (f"  (profile: {opts.profile})" if name in PROFILE_TASKS else ""))
        try:
            TASKS[name][2](runner)
        except TaskError as e:
            print(f"\n  FAILED {name}: {e}", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            print(f"\n  interrupted during {name}", file=sys.stderr)
            return 130
        print(f"=== {name} done in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
