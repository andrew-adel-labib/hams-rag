#!/usr/bin/env python
"""Publish each model's section of model_card.md as the README of its Hugging Face repo.

    python scripts/publish_model_cards.py --hf-user AndrOidBB7 --dry-run   # write the cards to build/model_cards/
    python scripts/publish_model_cards.py --hf-user AndrOidBB7             # upload them (needs HF_TOKEN, write)

Each card gets Hub metadata (license, base model, task, languages, dataset) on top, the model's section of
model_card.md, and links back to the GitHub repository for the code, data and results.
"""
import argparse
import os
import re
from pathlib import Path

import _bootstrap

ROOT = Path(_bootstrap.ROOT)
GITHUB = "https://github.com/andrew-adel-labib/hams-rag"
MODELS = {
    "hams-bge-m3-ft": {"license": "mit", "base_model": "BAAI/bge-m3", "pipeline_tag": "sentence-similarity",
                       "library_name": "sentence-transformers", "tags": ["embeddings", "retrieval", "arabic"]},
    "hams-reranker-ft": {"license": "apache-2.0", "base_model": "BAAI/bge-reranker-v2-m3",
                         "pipeline_tag": "text-ranking", "library_name": "sentence-transformers",
                         "tags": ["reranker", "cross-encoder", "retrieval", "arabic"]},
    "hams-qwen3-rag-lora": {"license": "apache-2.0", "base_model": "Qwen/Qwen3-4B", "pipeline_tag": "text-generation",
                            "library_name": "peft", "tags": ["lora", "qlora", "rag", "arabic"]},
    "hams-rewriter-lora": {"license": "apache-2.0", "base_model": "Qwen/Qwen3-1.7B", "pipeline_tag": "text-generation",
                           "library_name": "peft", "tags": ["lora", "query-rewriting", "rag", "arabic"]},
}


def sections(text: str) -> dict[str, str]:
    """{repo name: its section}, split on the '## N. name' headings of model_card.md."""
    out = {}
    parts = re.split(r"^## \d+\. ", text, flags=re.M)[1:]
    for part in parts:
        name = part.split(" ", 1)[0].strip()
        body = part.split("\n", 1)[1].rsplit("\n---", 1)[0].strip()
        out[name] = body
    return out


def absolute_links(text: str) -> str:
    """Repository paths in backticks (`results/x.md`) become links to GitHub."""
    def link(m):
        path = m.group(1)
        return f"[`{path}`]({GITHUB}/blob/main/{path})" if (ROOT / path.split("#")[0]).exists() else m.group(0)
    return re.sub(r"(?<!\[)`((?:results|scripts|configs|data|demo)/[^`\s]+)`", link, text)


def card(name: str, meta: dict, body: str, user: str) -> str:
    front = ["---", f"license: {meta['license']}", f"base_model: {meta['base_model']}",
             f"pipeline_tag: {meta['pipeline_tag']}", f"library_name: {meta['library_name']}",
             "language:", "- ar", "- en", "datasets:", f"- {user}/hams-kb-rag", "tags:",
             *[f"- {t}" for t in meta["tags"]], "---", ""]
    intro = [f"# {name}", "",
             f"Part of **Hams RAG**, a self-hosted Arabic/English retrieval-augmented generation system: "
             f"[code, data and benchmarks]({GITHUB}). Training data: "
             f"[{user}/hams-kb-rag](https://huggingface.co/datasets/{user}/hams-kb-rag). Before/after results: "
             f"[`results/before_after.md`]({GITHUB}/blob/main/results/before_after.md); component ablation: "
             f"[`results/ablation.md`]({GITHUB}/blob/main/results/ablation.md).", ""]
    return "\n".join(front + intro) + "\n" + absolute_links(body) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf-user", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    found = sections((ROOT / "model_card.md").read_text(encoding="utf-8"))
    missing = [m for m in MODELS if m not in found]
    if missing:
        raise SystemExit(f"model_card.md has no section for: {missing}")
    cards = {m: card(m, meta, found[m], args.hf_user) for m, meta in MODELS.items()}
    if args.dry_run:
        out = ROOT / "build" / "model_cards"
        out.mkdir(parents=True, exist_ok=True)
        for m, text in cards.items():
            (out / f"{m}.md").write_text(text, encoding="utf-8")
            print(f"wrote build/model_cards/{m}.md")
        return
    from huggingface_hub import HfApi
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("set HF_TOKEN (a token with write access) first")
    api = HfApi(token=token)
    for m, text in cards.items():
        api.upload_file(path_or_fileobj=text.encode("utf-8"), path_in_repo="README.md", repo_id=f"{args.hf_user}/{m}",
                        commit_message="Model card from model_card.md")
        print(f"published https://huggingface.co/{args.hf_user}/{m}")


if __name__ == "__main__":
    main()
