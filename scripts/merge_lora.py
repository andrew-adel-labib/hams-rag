#!/usr/bin/env python
"""Merge a LoRA adapter into its full-precision base model and save FP16 weights for vLLM.

Why: vLLM 0.9.2 applies runtime LoRA (``--enable-lora``) with Triton "punica" kernels that do not
compile on Turing GPUs (Kaggle T4: ``PassManager::run failed`` while the engine starts). Merged weights
need no LoRA kernel at all. The merge is exact, W' = W + (alpha / r) * B @ A, done in FP32 on the CPU
against the same base the adapter was trained on (``base_model_name_or_path``), then saved in FP16.

    python scripts/merge_lora.py --adapter models/hams-qwen3-rag-lora/final
    python scripts/merge_lora.py --adapter models/hams-rewriter-lora/final --out models/hams-rewriter-lora/merged

Re-running is free: the output records a digest of the adapter and is skipped while it matches.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import _bootstrap  # noqa: F401  (hams_rag importable, UTF-8 console)

INFO = "merge_info.json"


def adapter_digest(adapter: Path) -> str:
    h = hashlib.sha256()
    for name in ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"):
        p = adapter / name
        if p.exists():
            h.update(name.encode())
            with open(p, "rb") as fh:
                for block in iter(lambda: fh.read(1 << 20), b""):
                    h.update(block)
    return h.hexdigest()


def base_of(adapter: Path) -> str:
    cfg = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    return cfg["base_model_name_or_path"]


def is_current(out: Path, digest: str) -> bool:
    info = out / INFO
    if not (info.exists() and (out / "config.json").exists()):
        return False
    return json.loads(info.read_text(encoding="utf-8")).get("adapter_digest") == digest


def merge(adapter: Path, out: Path, base: str | None = None, dtype: str = "float16") -> Path:
    if not (adapter / "adapter_config.json").exists():
        raise SystemExit(f"no LoRA adapter at {adapter} (python tasks.py pull-models first)")
    digest = adapter_digest(adapter)
    if is_current(out, digest):
        print(f"merge_lora: {out} is up to date", flush=True)
        return out
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")         # CPU: leaves both GPUs to vLLM
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from hams_rag.training.common import dtype_kwarg

    base = base or base_of(adapter)
    t0 = time.time()
    print(f"merge_lora: {adapter} + {base} -> {out} ({dtype})", flush=True)
    model = AutoModelForCausalLM.from_pretrained(base, low_cpu_mem_usage=True, **dtype_kwarg(torch.float32))
    model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    model = model.to(getattr(torch, dtype))
    tmp = out.with_name(out.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(str(tmp), safe_serialization=True, max_shard_size="2GB")
    # The tokenizer (chat template) used in training: the adapter's copy when it has one, else the base's.
    tok_src = str(adapter) if (adapter / "tokenizer_config.json").exists() else base
    AutoTokenizer.from_pretrained(tok_src).save_pretrained(str(tmp))
    (tmp / INFO).write_text(json.dumps({"adapter": str(adapter), "adapter_digest": digest, "base_model": base,
                                        "dtype": dtype, "tokenizer": tok_src,
                                        "minutes": round((time.time() - t0) / 60, 1)}, indent=2), encoding="utf-8")
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    print(f"merge_lora: done in {time.time() - t0:.0f}s", flush=True)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True, type=Path, help="LoRA adapter dir (adapter_config.json)")
    ap.add_argument("--out", type=Path, help="output dir (default: <adapter>/../merged)")
    ap.add_argument("--base", help="base model (default: the adapter's base_model_name_or_path)")
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    a = ap.parse_args(argv)
    merge(a.adapter, a.out or a.adapter.parent / "merged", a.base, a.dtype)


if __name__ == "__main__":
    sys.exit(main())
