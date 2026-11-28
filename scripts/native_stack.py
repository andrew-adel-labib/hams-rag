#!/usr/bin/env python
"""Run the serving stack WITHOUT Docker: Kaggle / Colab 2x T4, or any GPU machine without Docker.

Same services and ports as docker-compose.yml, started as ordinary processes:

    service            docker-compose            native (this script, 2x T4 layout)
    vector store       qdrant container :6333    Qdrant 1.19.0 static binary :6333 (same version)
    generator          vllm-gen :8001            vLLM 0.9.2, GPU 0, AWQ (FP16 kernels on T4)
    rewriter           vllm-rewrite :8002        vLLM 0.9.2, GPU 1
    embedder/reranker  TEI containers (FP16)     in-process sentence-transformers, FP16, GPU 1
    sessions           Valkey                    in-memory (single API process)
    API + web UI       api container :8000       uvicorn :8000, GPU 1
    judge              judge container :8003     vLLM, both GPUs (tensor parallel), stack stopped

Model choices come from .env.<profile> exactly as in Docker (container paths /models/... are mapped to
./models/...), so base vs fine-tuned differ only in model paths. Usually driven by the task runner:

    python tasks.py native-setup                         # once per session: vLLM env + Qdrant binary
    python tasks.py evaluate --native --profile base     # up -> index -> calibrate -> API -> benchmarks
    python tasks.py judge --native                       # stack down -> judge -> score -> judge down

Direct use:  python scripts/native_stack.py {setup|up|api|down|judge-up|judge-down|status|env} [--profile P]
Standard library only. State and logs live in .native/ (git-ignored).
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_DIR = ROOT / ".native"
LOGS = RUN_DIR / "logs"
STATE = RUN_DIR / "state.json"
QDRANT_VERSION = "v1.19.0"          # same as the docker-compose image tag; qdrant-client 1.20 allows +-1 minor
QDRANT_DIR = Path(os.environ.get("HAMS_QDRANT_DIR", Path.home() / ".cache" / "hams-rag" / f"qdrant-{QDRANT_VERSION}"))
QDRANT_URL = (f"https://github.com/qdrant/qdrant/releases/download/{QDRANT_VERSION}/"
              "qdrant-x86_64-unknown-linux-musl.tar.gz")
VLLM_ENV = Path(os.environ.get("HAMS_VLLM_ENV", "/tmp/vllm-env"))
VLLM_PINS = ["vllm==0.9.2", "transformers==4.53.2"]   # transformers 5.x breaks vLLM 0.9.2 at import
JUDGE_MODEL = os.environ.get("HAMS_NATIVE_JUDGE_MODEL", "stelterlab/Mistral-Small-24B-Instruct-2501-AWQ")


def _f(name: str, default: str) -> str:
    return os.environ.get(name, default)


# 2x T4 (16 GB each, Turing: no BF16, no Marlin kernels). Every value can be overridden by env var.
LAYOUT = {
    "dtype": _f("HAMS_NATIVE_DTYPE", "half"),
    "awq_kernel": _f("HAMS_NATIVE_AWQ", "awq"),          # awq_marlin needs Ampere+; plain AWQ runs on T4
    "gen_gpu": _f("HAMS_NATIVE_GEN_GPU", "0"),
    "rew_gpu": _f("HAMS_NATIVE_REWRITE_GPU", "1"),
    "app_gpu": _f("HAMS_NATIVE_APP_GPU", "1"),          # API + in-process embedder/reranker + benchmarks
    "gen_util": _f("HAMS_NATIVE_GEN_UTIL", "0.85"),
    "rew_util": _f("HAMS_NATIVE_REWRITE_UTIL", "0.40"),
    "judge_gpus": _f("HAMS_NATIVE_JUDGE_GPUS", "0,1"),
    "judge_util": _f("HAMS_NATIVE_JUDGE_UTIL", "0.90"),
    "judge_len": _f("HAMS_NATIVE_JUDGE_MAX_LEN", "8192"),
    "judge_seqs": _f("HAMS_NATIVE_JUDGE_MAX_SEQS", "16"),
    "v1": _f("VLLM_USE_V1", "0"),                        # vLLM V1 engine needs compute capability >= 8.0
    # Prefix caching and chunked prefill route prompts through vLLM's Triton prefix-prefill kernel, which fails
    # to compile on Turing (T4: "PassManager::run failed" on the first request). Off by default here; the L4
    # (Docker) keeps both. Set HAMS_NATIVE_PREFIX_CACHE=1 on Ampere+ GPUs.
    "prefix_cache": _f("HAMS_NATIVE_PREFIX_CACHE", "0") == "1",
    # vLLM's runtime-LoRA (punica) Triton kernels do not compile on Turing either, so by default each adapter is
    # merged into its FP16 training base (scripts/merge_lora.py) and served under the adapter's name. The base
    # profile then serves the same FP16 generator (no AWQ), so before/after differ only in the fine-tuning.
    # HAMS_NATIVE_LORA=runtime keeps the Docker behaviour (AWQ base + --enable-lora) on Ampere+ GPUs.
    "lora": _f("HAMS_NATIVE_LORA", "merge"),
    "gen_base": _f("HAMS_NATIVE_GEN_BASE", "Qwen/Qwen3-4B"),   # the generator LoRA's training base
}
PORTS = {"qdrant": 6333, "gen": 8001, "rewrite": 8002, "api": 8000, "judge": 8003}
HEALTH = {"qdrant": "/readyz", "gen": "/health", "rewrite": "/health", "api": "/health", "judge": "/health"}


class StackError(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------ helpers
def log(msg: str) -> None:
    print(f"[native] {msg}", flush=True)


def read_env_file(profile: str) -> dict[str, str]:
    """KEY=VALUE pairs from .env.<profile>, with container paths /models/... mapped to ./models/...."""
    path = ROOT / f".env.{profile}"
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        out[key.strip()] = value.strip().replace("/models/", str(ROOT / "models") + "/")
    return out


def split_lora(extra: str) -> tuple[list[str], dict[str, str]]:
    """``*_EXTRA_FLAGS`` -> (the flags without vLLM's LoRA options, {served adapter name: adapter dir})."""
    toks, keep, adapters, i = shlex.split(extra), [], {}, 0
    while i < len(toks):
        t = toks[i]
        if t == "--enable-lora" or t.startswith(("--max-lora-rank=", "--lora-modules=")):
            i += 1
        elif t == "--max-lora-rank":
            i += 2
        elif t == "--lora-modules":
            i += 1
            while i < len(toks) and not toks[i].startswith("--"):
                name, path = toks[i].split("=", 1)
                adapters[name] = path
                i += 1
        else:
            keep.append(t)
            i += 1
    return keep, adapters


def serving_plan(profile: str) -> dict[str, dict]:
    """What the generator and rewriter vLLM servers load for ``profile`` (see LAYOUT["lora"])."""
    cfg = read_env_file(profile)
    plan = {}
    for role, model_key, quant_key, extra_key in (("gen", "GEN_MODEL", "GEN_QUANT_FLAGS", "GEN_EXTRA_FLAGS"),
                                                  ("rewrite", "REWRITE_MODEL", None, "REWRITE_EXTRA_FLAGS")):
        model = cfg.get(model_key, "")
        quant = quant_flags(cfg.get(quant_key, "")) if quant_key else []
        extra = cfg.get(extra_key, "")
        entry = {"model": model, "served": None, "adapter": None, "flags": [*quant, *shlex.split(extra)]}
        if LAYOUT["lora"] == "merge":
            if role == "gen":
                model, quant = LAYOUT["gen_base"], []
            flags, adapters = split_lora(extra)
            if len(adapters) > 1:
                raise StackError(f"{extra_key}: merge mode serves one adapter per server, got {sorted(adapters)}")
            served = model
            if adapters:
                (served, adapter), = adapters.items()
                entry["adapter"] = adapter
                model = str(Path(adapter).parent / "merged")
            entry.update(model=model, served=served, flags=[*quant, *flags])
        plan[role] = entry
    return plan


def native_env(profile: str) -> dict[str, str]:
    """Environment for every Python process of the native stack (API, index, calibration, benchmarks)."""
    env = {"HAMS_PROFILE": profile,
           "HAMS__VECTOR_STORE__BACKEND": "qdrant",
           "HAMS__VECTOR_STORE__URL": f"http://localhost:{PORTS['qdrant']}",
           "HAMS__SESSIONS__BACKEND": "memory"}
    if profile == "mock":                       # CPU rehearsal: stand-in models, real Qdrant server
        return env
    cfg = read_env_file(profile)
    env.update({"CUDA_VISIBLE_DEVICES": LAYOUT["app_gpu"],
                "HAMS__EMBEDDER__BACKEND": "local", "HAMS__RERANKER__BACKEND": "local",
                "HAMS__LLM__URL": f"http://localhost:{PORTS['gen']}/v1",
                "HAMS__REWRITER__URL": f"http://localhost:{PORTS['rewrite']}/v1"})
    if cfg.get("EMBED_MODEL"):
        env["HAMS__EMBEDDER__MODEL"] = cfg["EMBED_MODEL"]
    if cfg.get("RERANK_MODEL"):
        env["HAMS__RERANKER__MODEL"] = cfg["RERANK_MODEL"]
    plan = serving_plan(profile)                 # merge mode: the API asks for the names vLLM actually serves
    if plan["gen"]["served"]:
        env["HAMS__LLM__MODEL"] = plan["gen"]["served"]
    if plan["rewrite"]["served"]:
        env["HAMS__REWRITER__MODEL"] = plan["rewrite"]["served"]
    return env


def load_state() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}


def save_state(state: dict) -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def healthy(name: str, timeout: float = 3) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORTS[name]}{HEALTH[name]}", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def tail(path: Path, n: int = 40) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
    except OSError:
        return "(no log)"


def start(name: str, cmd: list[str], env: dict[str, str], wait_s: float) -> None:
    state = load_state()
    if name in state and alive(state[name]["pid"]) and healthy(name):
        if state[name].get("cmd") == cmd:
            log(f"{name} already running (pid {state[name]['pid']}, port {PORTS[name]})")
            return
        log(f"{name} is running with different settings: restarting it")
        stop(name)
        state = load_state()
    LOGS.mkdir(parents=True, exist_ok=True)
    logfile = LOGS / f"{name}.log"
    log(f"starting {name} on :{PORTS[name]}  (log: {logfile.relative_to(ROOT)})")
    if name != "qdrant":
        log(f"  cmd: {shlex.join(cmd)}")
    with open(logfile, "w", encoding="utf-8") as fh:
        proc = subprocess.Popen(cmd, cwd=ROOT, env={**os.environ, **env}, stdout=fh, stderr=subprocess.STDOUT,
                                start_new_session=True)
    state[name] = {"pid": proc.pid, "port": PORTS[name], "log": str(logfile), "cmd": cmd}
    save_state(state)
    deadline = time.monotonic() + wait_s
    last_note = 0.0
    while not healthy(name):
        if proc.poll() is not None:
            raise StackError(f"{name} exited with code {proc.returncode}. Last log lines:\n{tail(logfile)}")
        if time.monotonic() > deadline:
            stop(name)
            raise StackError(f"{name} not healthy after {wait_s:.0f}s. Last log lines:\n{tail(logfile)}")
        if time.monotonic() - last_note > 60:
            log(f"  waiting for {name} ...")
            last_note = time.monotonic()
        time.sleep(3)
    log(f"{name} ready")


def stop(name: str) -> None:
    state = load_state()
    info = state.pop(name, None)
    save_state(state)
    if not info or not alive(info["pid"]):
        return
    pid = info["pid"]
    log(f"stopping {name} (pid {pid})")
    for sig, wait in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
        try:
            os.killpg(pid, sig)
        except OSError:
            break
        deadline = time.monotonic() + wait
        while alive(pid) and time.monotonic() < deadline:
            time.sleep(0.5)
        if not alive(pid):
            break


def vllm_bin() -> str:
    found = os.environ.get("HAMS_VLLM_BIN") or (str(VLLM_ENV / "bin" / "vllm") if (VLLM_ENV / "bin" / "vllm").exists()
                                                 else shutil.which("vllm"))
    if not found:
        raise StackError("vLLM not found: run  python tasks.py native-setup  first")
    return found


def vllm_env(gpus: str) -> dict[str, str]:
    return {"CUDA_VISIBLE_DEVICES": gpus, "VLLM_USE_V1": LAYOUT["v1"]}


def cache_flags(chunked_prefill: bool = False) -> list[str]:
    """Prefix caching (+ chunked prefill for the generator) only where the GPU supports them (see LAYOUT)."""
    if not LAYOUT["prefix_cache"]:
        # Explicitly off, so no vLLM default (e.g. chunked prefill for >32K contexts) can turn them back on.
        return ["--no-enable-prefix-caching", *(["--no-enable-chunked-prefill"] if chunked_prefill else [])]
    return ["--enable-prefix-caching", *(["--enable-chunked-prefill"] if chunked_prefill else [])]


def quant_flags(flags: str) -> list[str]:
    return shlex.split(flags.replace("awq_marlin", LAYOUT["awq_kernel"]))


# ---------------------------------------------------------------------------------------- commands
def cmd_setup(args) -> None:
    """vLLM in its own Python 3.12 environment (never touches the notebook's torch) + the Qdrant binary.

    --profile mock installs only Qdrant (CPU rehearsal of the native stack).
    """
    if args.profile != "mock":
        setup_vllm()
    setup_qdrant()


def setup_vllm() -> None:
    if not (VLLM_ENV / "bin" / "python").exists():
        uv = shutil.which("uv") or "uv"
        log(f"creating {VLLM_ENV} (Python 3.12)")
        subprocess.run([uv, "venv", "-q", "--python", "3.12", str(VLLM_ENV)], check=True)
    uv = shutil.which("uv") or "uv"
    log(f"installing {' '.join(VLLM_PINS)} into {VLLM_ENV}")
    subprocess.run([uv, "pip", "install", "-q", "-p", str(VLLM_ENV / "bin" / "python"), *VLLM_PINS], check=True)
    subprocess.run([str(VLLM_ENV / "bin" / "python"), "-c",
                    "from vllm.entrypoints.cli.main import main; import vllm; print('vllm', vllm.__version__, 'import OK')"],
                   check=True)


def setup_qdrant() -> None:
    binary = QDRANT_DIR / "qdrant"
    if not binary.exists():
        QDRANT_DIR.mkdir(parents=True, exist_ok=True)
        archive = QDRANT_DIR / "qdrant.tar.gz"
        log(f"downloading Qdrant {QDRANT_VERSION}")
        urllib.request.urlretrieve(QDRANT_URL, archive)
        with tarfile.open(archive) as tar:
            tar.extract("qdrant", QDRANT_DIR)
        archive.unlink()
        binary.chmod(0o755)
    out = subprocess.run([str(binary), "--version"], capture_output=True, text=True, check=True).stdout.strip()
    log(f"{out} ready at {binary}")


def start_qdrant() -> None:
    binary = QDRANT_DIR / "qdrant"
    if not binary.exists():
        raise StackError("Qdrant binary missing: run  python tasks.py native-setup  first")
    storage = ROOT / "data" / "qdrant_native"
    env = {"QDRANT__STORAGE__STORAGE_PATH": str(storage / "storage"),
           "QDRANT__STORAGE__SNAPSHOTS_PATH": str(storage / "snapshots"),
           "QDRANT__SERVICE__HTTP_PORT": str(PORTS["qdrant"]), "QDRANT__SERVICE__GRPC_PORT": "6334",
           "QDRANT__SERVICE__HOST": "127.0.0.1", "QDRANT__TELEMETRY_DISABLED": "true"}
    start("qdrant", [str(binary)], env, wait_s=120)


def merge_adapter(adapter: str, out: str) -> None:
    """Merged FP16 weights for a LoRA adapter (CPU, skipped while up to date): see scripts/merge_lora.py."""
    if not Path(adapter, "adapter_config.json").exists():
        raise StackError(f"LoRA adapter missing: {adapter}  (python tasks.py pull-models first)")
    cmd = [sys.executable, str(ROOT / "scripts" / "merge_lora.py"), "--adapter", adapter, "--out", out]
    if subprocess.run(cmd, cwd=ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}).returncode:
        raise StackError(f"merging {adapter} failed (output above)")


def cmd_up(args) -> None:
    """Qdrant + generator + rewriter for --profile (the API starts separately, after indexing)."""
    start_qdrant()
    if args.profile == "mock":
        log("profile mock: stand-in LLM and rewriter, no vLLM needed")
        return
    plan = serving_plan(args.profile)
    vllm = vllm_bin()
    for spec in plan.values():
        if spec["adapter"]:
            merge_adapter(spec["adapter"], spec["model"])
    common = ["--host", "127.0.0.1", "--dtype", LAYOUT["dtype"], "--max-num-seqs", "16"]

    def server(role: str, port: int, max_len: str, util: str, chunked: bool) -> list[str]:
        spec = plan[role]
        named = ["--served-model-name", spec["served"]] if spec["served"] else []
        return [vllm, "serve", spec["model"], *named, "--port", str(port), *common, "--max-model-len", max_len,
                *cache_flags(chunked_prefill=chunked), "--gpu-memory-utilization", util, *spec["flags"]]

    gen = server("gen", PORTS["gen"], "6144", LAYOUT["gen_util"], chunked=True)
    rew = server("rewrite", PORTS["rewrite"], "2048", LAYOUT["rew_util"], chunked=False)
    start("gen", gen, vllm_env(LAYOUT["gen_gpu"]), wait_s=1800)
    start("rewrite", rew, vllm_env(LAYOUT["rew_gpu"]), wait_s=1200)


def cmd_api(args) -> None:
    """(Re)start the API so it reloads the index and the calibration, like `docker compose restart api`."""
    stop("api")
    cmd = [sys.executable, "-m", "uvicorn", "hams_rag.api.app:app", "--host", "0.0.0.0",
           "--port", str(PORTS["api"]), "--timeout-keep-alive", "30"]
    start("api", cmd, native_env(args.profile), wait_s=900)


def cmd_down(_args) -> None:
    for name in ("api", "rewrite", "gen", "judge", "qdrant"):
        stop(name)
    log("all native services stopped")


def cmd_judge_up(_args) -> None:
    for name in ("api", "rewrite", "gen"):          # the judge needs both GPUs
        stop(name)
    tp = str(len(LAYOUT["judge_gpus"].split(",")))
    cmd = [vllm_bin(), "serve", JUDGE_MODEL, "--served-model-name", "hams-judge", "--host", "127.0.0.1",
           "--port", str(PORTS["judge"]), "--tensor-parallel-size", tp, "--dtype", LAYOUT["dtype"],
           "--quantization", LAYOUT["awq_kernel"], "--max-model-len", LAYOUT["judge_len"],
           "--gpu-memory-utilization", LAYOUT["judge_util"], "--max-num-seqs", LAYOUT["judge_seqs"],
           *cache_flags()]
    start("judge", cmd, vllm_env(LAYOUT["judge_gpus"]), wait_s=2400)


def cmd_judge_down(_args) -> None:
    stop("judge")


def cmd_status(_args) -> None:
    state = load_state()
    if not state:
        log("no native services recorded")
    for name, info in state.items():
        up = "healthy" if healthy(name) else ("running" if alive(info["pid"]) else "dead")
        log(f"{name:<8} pid {info['pid']:<8} :{info['port']:<5} {up:<8} log {Path(info['log']).relative_to(ROOT)}")


def cmd_env(args) -> None:
    for key, value in native_env(args.profile).items():
        print(f"{key}={value}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["setup", "up", "api", "down", "judge-up", "judge-down", "status", "env"])
    ap.add_argument("--profile", default=os.environ.get("HAMS_PROFILE", "finetuned"),
                    choices=["base", "finetuned", "mock"])
    args = ap.parse_args()
    handler = {"setup": cmd_setup, "up": cmd_up, "api": cmd_api, "down": cmd_down, "judge-up": cmd_judge_up,
               "judge-down": cmd_judge_down, "status": cmd_status, "env": cmd_env}[args.command]
    try:
        handler(args)
    except StackError as e:
        print(f"[native] ERROR: {e}", file=sys.stderr)
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        print(f"[native] ERROR: command failed ({e.returncode}): {shlex.join(map(str, e.cmd))}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
