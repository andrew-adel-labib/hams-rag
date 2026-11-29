#!/usr/bin/env python
"""Move models and the dataset between this machine and your Hugging Face namespace.

    python scripts/hub.py pull-models --hf-user NAME     # 4 fine-tuned models -> models/<repo>/final
    python scripts/hub.py pull-data   --hf-user NAME     # private dataset repo -> data/
    python scripts/hub.py push-data   --hf-user NAME     # data/ -> private dataset repo
    python scripts/hub.py push-results --hf-user NAME    # results/ -> private results repo (between sessions)
    python scripts/hub.py pull-results --hf-user NAME    # private results repo -> results/

Needs ``huggingface_hub`` (installed with the ``ml`` extra) and, for private repos, HF_TOKEN in the
environment or a prior ``huggingface-cli login``. Usually run through ``uv run tasks.py pull-models``.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import _bootstrap

ROOT = Path(_bootstrap.ROOT)
MODEL_REPOS = ("hams-bge-m3-ft", "hams-reranker-ft", "hams-qwen3-rag-lora", "hams-rewriter-lora")
MODEL_IGNORE = ["last-checkpoint/*", "checkpoint-*/*", "training_logs/*"]
DATASET_REPO = "hams-kb-rag"
# benchmark outputs move between GPU sessions (e.g. Kaggle: base run, fine-tuned run, judge run) through
# their own private dataset repo, so pull-data never mixes them into data/
RESULTS_REPO = "hams-rag-results"
# never uploaded: the serving index and user uploads are rebuilt locally. data/prep_index IS uploaded
# (the training scripts mine negatives from it), so later sessions skip data preparation entirely.
DATA_IGNORE = ["index/*", "uploads/*", "qdrant_native/*"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["pull-models", "pull-data", "push-data", "pull-results", "push-results",
                                       "pull-train-logs"])
    ap.add_argument("--hf-user", default=os.environ.get("HF_USER"), required=os.environ.get("HF_USER") is None)
    ap.add_argument("--dataset-repo", default=DATASET_REPO)
    ap.add_argument("--results-repo", default=RESULTS_REPO)
    ap.add_argument("--revision", default=None, help="branch or tag (pull) / commit message (push)")
    args = ap.parse_args()
    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError:
        sys.exit("huggingface_hub is missing: install the ML extra (uv run tasks.py install)")
    token = os.environ.get("HF_TOKEN") or None

    if args.action == "pull-train-logs":
        from huggingface_hub import hf_hub_download

        out = ROOT / "results" / "train_logs"
        out.mkdir(parents=True, exist_ok=True)
        for repo in MODEL_REPOS:
            # training_info.json = the training script's report (config, hardware, minutes, eval curve, final eval)
            src = hf_hub_download(f"{args.hf_user}/{repo}", "training_info.json", token=token, revision=args.revision)
            shutil.copyfile(src, out / f"{repo}.json")
            print(f"{args.hf_user}/{repo}/training_info.json -> results/train_logs/{repo}.json")
    elif args.action == "pull-models":
        for repo in MODEL_REPOS:
            dest = ROOT / "models" / repo / "final"
            print(f"{args.hf_user}/{repo} -> {dest.relative_to(ROOT)}")
            # the final model only: training checkpoints and logs on the Hub are several GB and not needed here
            snapshot_download(f"{args.hf_user}/{repo}", local_dir=dest, revision=args.revision, token=token,
                              ignore_patterns=MODEL_IGNORE)
    elif args.action == "pull-data":
        repo = f"{args.hf_user}/{args.dataset_repo}"
        print(f"{repo} (dataset) -> data/")
        snapshot_download(repo, repo_type="dataset", local_dir=ROOT / "data", revision=args.revision, token=token)
    elif args.action == "pull-results":
        repo = f"{args.hf_user}/{args.results_repo}"
        api = HfApi(token=token)
        if not api.repo_exists(repo, repo_type="dataset"):
            if not token:
                sys.exit(f"{repo} not visible: it is private, so set HF_TOKEN in this terminal first "
                         "(Windows: set HF_TOKEN=<your token>; macOS/Linux: export HF_TOKEN=<your token>)")
            print(f"{repo} does not exist yet: nothing to pull (the first push-results creates it)")
            return
        print(f"{repo} (dataset) -> results/")
        snapshot_download(repo, repo_type="dataset", local_dir=ROOT / "results", revision=args.revision,
                          token=token, ignore_patterns=[".gitattributes", "README.md"])
    elif args.action == "push-results":
        repo = f"{args.hf_user}/{args.results_repo}"
        api = HfApi(token=token)
        api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
        api.upload_folder(folder_path=ROOT / "results", repo_id=repo, repo_type="dataset",
                          ignore_patterns=[".gitkeep", "**/.cache/**", ".cache/**"],
                          commit_message=args.revision or "Upload results")
        print(f"results/ -> {repo} (private dataset)")
    else:
        repo = f"{args.hf_user}/{args.dataset_repo}"
        api = HfApi(token=token)
        api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
        api.upload_folder(folder_path=ROOT / "data", repo_id=repo, repo_type="dataset",
                          ignore_patterns=DATA_IGNORE, commit_message=args.revision or "Upload dataset")
        print(f"data/ -> {repo} (private dataset; ignored: {', '.join(DATA_IGNORE)})")


if __name__ == "__main__":
    main()
