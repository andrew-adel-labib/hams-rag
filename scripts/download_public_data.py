#!/usr/bin/env python
"""Download public retrieval data used as a training regularizer and out-of-domain check.

    python scripts/download_public_data.py                    # MIRACL Arabic (Apache-2.0)
    python scripts/download_public_data.py --langs ar en      # + English (its corpus is ~33M passages: slow)

Writes data/public/miracl_{lang}_train.jsonl  ({"anchor","positive","negative"})
       data/public/miracl_ar_dev.jsonl         ({"query","positives","negatives"}) for OOD evaluation
       data/public/SOURCE.json                 (files read, counts)
Source: MIRACL, https://huggingface.co/datasets/miracl/miracl (topics + human relevance judgements) and
https://huggingface.co/datasets/miracl/miracl-corpus (passages), license Apache-2.0.
The repo's loading script no longer runs (`datasets` >= 4 dropped scripts) and its parquet branch only has a
"default" config, so this script reads the published raw files directly: topics (qid<TAB>query), qrels
(TREC: qid Q0 docid relevance; 1 = relevant, 0 = judged NOT relevant by native speakers), and corpus shards
(JSON lines: docid, title, text), keeping only the judged passages. No dataset script is executed.
Do NOT add mMARCO (MS MARCO terms are non-commercial) without stating it in LICENSES.md.
"""
import argparse
import gzip
import json
import random
from collections import defaultdict
from pathlib import Path

import _bootstrap

TOPICS_REPO = "miracl/miracl"
CORPUS_REPO = "miracl/miracl-corpus"


def pick(files: list[str], prefix: str, contains: str, suffix: str) -> list[str]:
    return sorted(f for f in files if f.startswith(prefix) and contains in f and f.endswith(suffix))


def read_topics(path: str) -> dict[str, str]:
    out = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                out[parts[0]] = parts[1]
    return out


def read_qrels(path: str) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = defaultdict(dict)
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 4:
                out[parts[0]][parts[2]] = int(parts[3])
    return out


def passage(p: dict) -> str:
    return f"{p.get('title', '')} | {p.get('text', '')}".strip(" |")


class Miracl:
    """MIRACL from its raw files. ``api``/``download`` are injectable for tests."""

    def __init__(self, token=None, api=None, download=None):
        if api is None or download is None:
            from huggingface_hub import HfApi, hf_hub_download
            api = api or HfApi(token=token)
            download = download or (lambda repo, name: hf_hub_download(repo, name, repo_type="dataset", token=token))
        self.api, self.download = api, download
        self._files: dict[str, list[str]] = {}
        self.used: list[str] = []

    def files(self, repo: str) -> list[str]:
        if repo not in self._files:
            self._files[repo] = self.api.list_repo_files(repo, repo_type="dataset")
        return self._files[repo]

    def judgements(self, lang: str, split: str):
        prefix = f"miracl-v1.0-{lang}/"
        topics = pick(self.files(TOPICS_REPO), prefix + "topics/", f"-{split}", ".tsv")
        qrels = pick(self.files(TOPICS_REPO), prefix + "qrels/", f"-{split}", ".tsv")
        if not topics or not qrels:
            raise RuntimeError(f"no {lang}/{split} topics or qrels under {TOPICS_REPO}/{prefix}")
        self.used += [f"{TOPICS_REPO}/{topics[0]}", f"{TOPICS_REPO}/{qrels[0]}"]
        return read_topics(self.download(TOPICS_REPO, topics[0])), read_qrels(self.download(TOPICS_REPO, qrels[0]))

    def passages(self, lang: str, wanted: set[str]) -> dict[str, dict]:
        shards = pick(self.files(CORPUS_REPO), f"miracl-corpus-v1.0-{lang}/", "", ".jsonl.gz")
        if not shards:
            raise RuntimeError(f"no corpus shards under {CORPUS_REPO}/miracl-corpus-v1.0-{lang}/")
        found: dict[str, dict] = {}
        for i, name in enumerate(shards, 1):
            with gzip.open(self.download(CORPUS_REPO, name), "rt", encoding="utf-8") as fh:
                for line in fh:
                    doc = json.loads(line)
                    if doc.get("docid") in wanted:
                        found[doc["docid"]] = doc
            print(f"  corpus {lang}: shard {i}/{len(shards)}, {len(found)}/{len(wanted)} judged passages found",
                  flush=True)
            if len(found) == len(wanted):
                break
        self.used.append(f"{CORPUS_REPO}/miracl-corpus-v1.0-{lang}/ ({i} of {len(shards)} shards read)")
        return found

    def load(self, lang: str, plan: dict[str, int | None], rng: random.Random) -> dict[str, list[dict]]:
        """{split: max queries} -> {split: rows (query, positive_passages, negative_passages)}.

        All splits of one language share a single pass over the corpus."""
        picked = {}
        for split, max_queries in plan.items():
            topics, qrels = self.judgements(lang, split)
            qids = [q for q in topics if any(v > 0 for v in qrels.get(q, {}).values())]
            rng.shuffle(qids)
            picked[split] = (topics, qrels, qids[:max_queries] if max_queries else qids)
        wanted = {d for _, qrels, qids in picked.values() for q in qids for d in qrels[q]}
        docs = self.passages(lang, wanted)
        out = {}
        for split, (topics, qrels, qids) in picked.items():
            rows = []
            for q in qids:
                pos = [docs[d] for d, r in qrels[q].items() if r > 0 and d in docs]
                neg = [docs[d] for d, r in qrels[q].items() if r <= 0 and d in docs]
                if pos:
                    rows.append({"query": topics[q], "positive_passages": pos, "negative_passages": neg})
            out[split] = rows
        return out


def main() -> None:
    import os

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/public")
    ap.add_argument("--langs", nargs="+", default=["ar"], help="training regularizer languages (default: ar)")
    ap.add_argument("--max-train", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = Path(_bootstrap.ROOT) / args.out
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    m = Miracl(token=os.environ.get("HF_TOKEN") or None)
    counts = {}
    for lang in dict.fromkeys([*args.langs, "ar"]):          # Arabic always: its dev split is the OOD check
        plan = {"train": int(args.max_train * 1.2)} if lang in args.langs else {}
        if lang == "ar":
            plan["dev"] = None
        data = m.load(lang, plan, rng)
        if "train" in data:
            rows = [{"anchor": r["query"], "positive": passage(r["positive_passages"][0]),
                     "negative": passage(rng.choice(r["negative_passages"]))}
                    for r in data["train"] if r["negative_passages"]][: args.max_train]
            (out / f"miracl_{lang}_train.jsonl").write_text(
                "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
            counts[f"miracl_{lang}_train"] = len(rows)
            print(f"miracl {lang} train: {len(rows)} rows")
        if "dev" in data:
            rows = [{"query": r["query"], "positives": [passage(p) for p in r["positive_passages"]],
                     "negatives": [passage(p) for p in r["negative_passages"]]} for r in data["dev"]]
            (out / "miracl_ar_dev.jsonl").write_text(
                "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
            counts["miracl_ar_dev"] = len(rows)
            print(f"miracl ar dev: {len(rows)} queries")
    (out / "SOURCE.json").write_text(json.dumps({"dataset": "MIRACL v1.0 (Apache-2.0), raw files", "files": m.used,
                                                 "rows": counts}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
