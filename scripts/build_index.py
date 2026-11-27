#!/usr/bin/env python
"""Build every index from scratch: chunk store, Tantivy (BM25) and Qdrant (dense).

    python scripts/build_index.py                          # profile from HAMS_PROFILE (default finetuned)
    python scripts/build_index.py --profile base           # base embeddings -> kb_chunks_base collection
    python scripts/build_index.py --profile mock           # CPU smoke
    python scripts/build_index.py --keyword-only           # Quick Search only (no embedder needed)
    python scripts/build_index.py --rebuild dense          # re-embed from the chunk store (e.g. new model)

Also loads data/chunk_questions.jsonl (suggested follow-ups) when present.
"""
import argparse
import json
import time
from pathlib import Path

import _bootstrap

from hams_rag.config import load_settings
from hams_rag.knowledge_base import KnowledgeBase
from hams_rag.models.embedder import build_embedder


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default=None, help="defaults to paths.corpus_dir")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--keyword-only", action="store_true")
    ap.add_argument("--rebuild", choices=["keyword", "dense"], default=None)
    ap.add_argument("--questions", default="data/chunk_questions.jsonl")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    settings = load_settings(args.config, profile=args.profile)
    embedder = None if args.keyword_only else build_embedder(settings.embedder)
    kb = KnowledgeBase(settings, embedder)
    t0 = time.perf_counter()
    if args.rebuild == "keyword":
        print(f"keyword index rebuilt: {kb.rebuild_keyword_index()} chunks")
    elif args.rebuild == "dense":
        print(f"dense index rebuilt: {kb.rebuild_dense_index()} chunks")
    else:
        corpus = Path(args.corpus) if args.corpus else settings.paths.corpus_dir
        kb.reset()
        report = kb.ingest_path(corpus, force=True)
        failed = [f for f in report.files if f.status == "failed"]
        print(f"indexed {len(report.files) - len(failed)} files / {report.total_chunks} chunks from {corpus}")
        for f in failed:
            print(f"  FAILED {f.path}: {f.error}")
    qpath = Path(_bootstrap.ROOT) / args.questions
    if qpath.exists():
        known = {c.chunk_id for c in kb.store.iter_chunks()}
        rows = [json.loads(l) for l in qpath.read_text(encoding="utf-8").splitlines() if l.strip()]
        kb.store.add_questions((r["chunk_id"], r["language"], r["question"]) for r in rows if r["chunk_id"] in known)
        print(f"follow-up questions loaded: {len(rows)}")
    print(f"profile={settings.profile} elapsed={(time.perf_counter() - t0):.1f}s")
    print(json.dumps(kb.stats()))


if __name__ == "__main__":
    main()
