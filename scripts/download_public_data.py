#!/usr/bin/env python
"""Download public retrieval data used as a training regularizer and out-of-domain check.

    python scripts/download_public_data.py                    # MIRACL ar + en (Apache-2.0)

Writes data/public/miracl_{ar,en}_train.jsonl  ({"anchor","positive","negative"})
       data/public/miracl_ar_dev.jsonl         ({"query","positives","negatives"}) for OOD evaluation
Source: https://huggingface.co/datasets/miracl/miracl (license Apache-2.0; verify on the card).
MIRACL is published as a loading-script dataset; recent `datasets` releases no longer run
scripts, so we read the Hub's auto-converted parquet branch first and fall back to the script.
Do NOT add mMARCO (MS MARCO terms are non-commercial) without stating it in LICENSES.md.
"""
import argparse
import json
import random
from pathlib import Path

import _bootstrap


def load_split(lang: str, split: str):
    from datasets import load_dataset

    errors = []
    for kwargs in ({"revision": "refs/convert/parquet"}, {"trust_remote_code": True}):
        try:
            return load_dataset("miracl/miracl", lang, split=split, **kwargs)
        except Exception as exc:
            errors.append(f"{kwargs}: {exc}")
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


if __name__ == "__main__":
    main()
