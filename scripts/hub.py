#!/usr/bin/env python
"""Move models and the dataset between this machine and your Hugging Face namespace.

    python scripts/hub.py pull-models --hf-user NAME     # 4 fine-tuned models -> models/<repo>/final
    python scripts/hub.py pull-data   --hf-user NAME     # private dataset repo -> data/
    python scripts/hub.py push-data   --hf-user NAME     # data/ -> private dataset repo

Needs ``huggingface_hub`` (installed with the ``ml`` extra) and, for private repos, HF_TOKEN in the
environment or a prior ``huggingface-cli login``. Usually run through ``uv run tasks.py pull-models``.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import _bootstrap

ROOT = Path(_bootstrap.ROOT)
MODEL_REPOS = ("hams-bge-m3-ft", "hams-reranker-ft", "hams-qwen3-rag-lora", "hams-rewriter-lora")
DATASET_REPO = "hams-kb-rag"
# never uploaded: the serving index and user uploads are rebuilt locally. data/prep_index IS uploaded
# (the training scripts mine negatives from it), so later sessions skip data preparation entirely.
DATA_IGNORE = ["index/*", "uploads/*"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["pull-models", "pull-data", "push-data"])
    ap.add_argument("--hf-user", default=os.environ.get("HF_USER"), required=os.environ.get("HF_USER") is None)
    ap.add_argument("--dataset-repo", default=DATASET_REPO)
    ap.add_argument("--revision", default=None, help="branch or tag (pull) / commit message (push)")
    args = ap.parse_args()
    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError:
        sys.exit("huggingface_hub is missing: install the ML extra (uv run tasks.py install)")
    token = os.environ.get("HF_TOKEN") or None

    if args.action == "pull-models":
        for repo in MODEL_REPOS:
            dest = ROOT / "models" / repo / "final"
            print(f"{args.hf_user}/{repo} -> {dest.relative_to(ROOT)}")
            snapshot_download(f"{args.hf_user}/{repo}", local_dir=dest, revision=args.revision, token=token)
    elif args.action == "pull-data":
        repo = f"{args.hf_user}/{args.dataset_repo}"
        print(f"{repo} (dataset) -> data/")
        snapshot_download(repo, repo_type="dataset", local_dir=ROOT / "data", revision=args.revision, token=token)
    else:
        repo = f"{args.hf_user}/{args.dataset_repo}"
        api = HfApi(token=token)
        api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
        api.upload_folder(folder_path=ROOT / "data", repo_id=repo, repo_type="dataset",
                          ignore_patterns=DATA_IGNORE, commit_message=args.revision or "Upload dataset")
        print(f"data/ -> {repo} (private dataset; ignored: {', '.join(DATA_IGNORE)})")


if __name__ == "__main__":
    main()
