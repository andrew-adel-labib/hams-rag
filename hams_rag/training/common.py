"""Training utilities shared by all fine-tuning scripts.

* Version-robust argument construction: library argument names drift between releases
  (e.g. eval_strategy vs evaluation_strategy, max_length vs max_seq_length). ``filter_kwargs``
  keeps only the parameters the installed class accepts and logs what it dropped.
* Precision auto-detection: BF16 on Ampere/Ada/Hopper (A100, L4, RTX 30/40), FP16 on Turing
  (T4 on Kaggle/Colab free tiers), FP32 on CPU.
* Free-GPU friendliness: automatic resume from the last checkpoint and optional checkpoint
  pushes to the Hugging Face Hub, so a 12-hour Kaggle/Colab session limit never loses work.
"""
from __future__ import annotations

import inspect
import json
import logging
import os
import random
from pathlib import Path
from typing import Any

import yaml

log = logging.getLogger("hams_rag.training")


def load_yaml_section(path: str | Path, section: str) -> dict:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if section not in data:
        raise KeyError(f"section '{section}' missing in {path}")
    return data[section]


def read_jsonl(path: str | Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def filter_kwargs(cls_or_fn, kwargs: dict[str, Any], aliases: dict[str, str] | None = None) -> dict:
    params = inspect.signature(cls_or_fn).parameters
    if any(p.kind == p.VAR_KEYWORD for p in params.values()) and not aliases:
        return kwargs
    out, dropped = {}, []
    for k, v in kwargs.items():
        if k in params:
            out[k] = v
        elif aliases and k in aliases and aliases[k] in params:
            out[aliases[k]] = v
        else:
            dropped.append(k)
    if dropped:
        log.warning("%s: ignoring unsupported arguments %s", getattr(cls_or_fn, "__name__", cls_or_fn), dropped)
    return out


def precision_flags() -> dict:
    try:
        import torch
    except ImportError:
        return {"bf16": False, "fp16": False}
    if not torch.cuda.is_available():
        return {"bf16": False, "fp16": False}
    if native_bf16(torch):
        return {"bf16": True, "fp16": False}
    return {"bf16": False, "fp16": True}  # T4 / V100 / P100


def native_bf16(torch) -> bool:
    """BF16 in hardware (Ampere, compute capability 8.0+). Recent torch reports
    ``is_bf16_supported() == True`` on a T4 because it can EMULATE BF16, which is far slower than FP16."""
    major, _ = torch.cuda.get_device_capability(0)
    return major >= 8 and torch.cuda.is_bf16_supported()


def compute_dtype():
    import torch

    flags = precision_flags()
    return torch.bfloat16 if flags["bf16"] else torch.float16 if flags["fp16"] else torch.float32


def last_checkpoint(output_dir: str | Path) -> str | None:
    p = Path(output_dir)
    if not p.exists():
        return None
    ckpts = sorted((c for c in p.glob("checkpoint-*") if c.is_dir()), key=lambda c: int(c.name.split("-")[-1]))
    return str(ckpts[-1]) if ckpts else None


def seed_everything(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np
        import torch

        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def gpu_summary() -> dict:
    try:
        import torch

        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            return {"gpu": p.name, "vram_gb": round(p.total_memory / 1e9, 1), "count": torch.cuda.device_count(),
                    **precision_flags()}
    except ImportError:
        pass
    return {"gpu": None}


def load_training_config(path: str | Path, section: str, preset: str | None = None) -> dict:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    cfg = dict(data[section])
    if preset:
        cfg.update((data.get("presets", {}).get(preset, {}) or {}).get(section, {}))
    cfg["seed"] = data.get("seed", 42)
    cfg["hf_namespace"] = data.get("hf_namespace")
    cfg["preset"] = preset
    return cfg


FINAL_MARKER = "training_info.json"


def mark_final_on_hub(hub_id: str, info_path: str | Path) -> None:
    """Upload training_info.json next to the final model: the notebook skips a stage whose Hub repo has it.

    (Checkpoint pushes also write model files to the repo root, so model files alone do not prove completion.)
    """
    from huggingface_hub import HfApi

    HfApi().upload_file(path_or_fileobj=str(info_path), path_in_repo=FINAL_MARKER, repo_id=hub_id,
                        commit_message="training finished: final model + training_info.json")
