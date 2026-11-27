#!/usr/bin/env python
"""Download public retrieval data used as a training regularizer and out-of-domain check.

    python scripts/download_public_data.py                    # MIRACL ar + en (Apache-2.0)

Writes data/public/miracl_{ar,en}_train.jsonl  ({"anchor","positive","negative"})
       data/public/miracl_ar_dev.jsonl         ({"query","positives","negatives"}) for OOD evaluation
Source: MIRACL (https://huggingface.co/datasets/miracl/miracl, Apache-2.0). The official repo is a
loading-script dataset, which `datasets` >= 4 no longer runs, and its auto-converted parquet branch only
holds a "default" config. So the same MIRACL queries and relevance judgements (with passage texts) are read
from Cohere's parquet mirror, Cohere/miracl-{lang}-queries-22-12 (Apache-2.0; its embedding column is
dropped), with the official repo as fallback. data/public/SOURCE.json records which source was used.
Do NOT add mMARCO (MS MARCO terms are non-commercial) without stating it in LICENSES.md.
"""
import argparse
import json
import random
from pathlib import Path

import _bootstrap

SOURCES = (  # (name, repo, config, extra kwargs): first that loads wins
    ("cohere-parquet-mirror", "Cohere/miracl-{lang}-queries-22-12", None, {}),
    ("official-parquet-branch", "miracl/miracl", "{lang}", {"revision": "refs/convert/parquet"}),
    ("official-script", "miracl/miracl", "{lang}", {"trust_remote_code": True}),
)
USED: dict[str, str] = {}


def load_split(lang: str, split: str, load_dataset=None):
    """MIRACL rows with query, positive_passages, negative_passages (passages: title, text)."""
    if load_dataset is None:
        from datasets import load_dataset
    errors = []
    for name, repo, config, kwargs in SOURCES:
        repo_id = repo.format(lang=lang)
        try:
            args = (repo_id,) if config is None else (repo_id, config.format(lang=lang))
            ds = load_dataset(*args, split=split, **kwargs)
            if "emb" in getattr(ds, "column_names", []):
                ds = ds.remove_columns("emb")       # Cohere's query embeddings: not needed
            USED[f"{lang}/{split}"] = f"{name}: {repo_id}"
            print(f"miracl {lang} {split}: loaded from {repo_id} ({name})")
            return ds
        except Exception as exc:
            errors.append(f"{repo_id} {kwargs}: {str(exc).splitlines()[0][:200]}")
    raise RuntimeError("could not load MIRACL:\n" + "\n".join(errors))


def passage(p: dict) -> str:
    return f"{p.get('title', '')} | {p.get('text', '')}".strip(" |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/public")
    ap.add_argument("--max-train", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = Path(_bootstrap.ROOT) / args.out
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    for lang in ("ar", "en"):
        ds = load_split(lang, "train")
        rows = []
        for r in ds:
            if r["positive_passages"] and r["negative_passages"]:
                rows.append({"anchor": r["query"], "positive": passage(r["positive_passages"][0]),
                             "negative": passage(rng.choice(r["negative_passages"]))})
        rng.shuffle(rows)
        (out / f"miracl_{lang}_train.jsonl").write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows[: args.max_train]), encoding="utf-8")
        print(f"miracl {lang} train: {min(len(rows), args.max_train)} rows")
    dev = load_split("ar", "dev")
    rows = [{"query": r["query"], "positives": [passage(p) for p in r["positive_passages"]],
             "negatives": [passage(p) for p in r["negative_passages"]]} for r in dev if r["positive_passages"]]
    (out / "miracl_ar_dev.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    print(f"miracl ar dev: {len(rows)} queries")
    (out / "SOURCE.json").write_text(json.dumps({"dataset": "MIRACL (Apache-2.0)", "splits": USED}, indent=2),
                                     encoding="utf-8")


if __name__ == "__main__":
    main()
