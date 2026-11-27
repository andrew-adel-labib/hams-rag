#!/usr/bin/env python
"""Incrementally add or update documents (PDF, DOCX, TXT, MD, HTML) in the knowledge bank.

Each new/changed file is parsed, chunked, and written to the chunk store, the BM25 index and
(unless --keyword-only) the dense index (embedded with the profile's embedder). Unchanged files
(same SHA-256) are skipped; changed files replace their previous chunks everywhere.

    python scripts/ingest.py --path data/corpus/
    python scripts/ingest.py --path new_policy.pdf --force
    python scripts/ingest.py --delete policy_returns_ar
    python scripts/ingest.py --profile mock --path demo/sample_docs        # CPU
    python scripts/ingest.py --api http://localhost:8000 --path new_policy.pdf
    python scripts/ingest.py --api http://localhost:8000 --delete policy_returns_ar

While the Docker stack is running, use --api: the API container owns the index writer (Tantivy allows
one), so documents must be sent to it rather than written to data/index from the host. The web UI's
upload box does the same.
"""
import argparse
import json
import logging
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

from hams_rag.config import load_settings
from hams_rag.knowledge_base import KnowledgeBase
from hams_rag.models.embedder import build_embedder

SUPPORTED = {".pdf", ".docx", ".txt", ".md", ".html", ".htm"}


def collect(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in SUPPORTED)
        elif p.is_file():
            files.append(p)
        else:
            print(f"not found: {p}", file=sys.stderr)
    return files


def run_api(args) -> int:
    import httpx

    base = args.api.rstrip("/")
    ok = True
    with httpx.Client(timeout=600) as client:
        for doc_id in args.delete:
            r = client.delete(f"{base}/v1/documents/{doc_id}")
            ok &= r.is_success
            print(json.dumps({"deleted": doc_id, "found": r.is_success}, ensure_ascii=False))
        files = collect(args.path)
        for i in range(0, len(files), 16):            # batches keep each request small
            batch = files[i:i + 16]
            handles = [open(f, "rb") for f in batch]
            try:
                r = client.post(f"{base}/v1/ingest", files=[("files", (f.name, h)) for f, h in zip(batch, handles)])
            finally:
                for h in handles:
                    h.close()
            if not r.is_success:
                print(f"HTTP {r.status_code}: {r.text}", file=sys.stderr)
                return 1
            rep = r.json()
            for f in rep["files"]:
                line = f"{f['status']:<9} {f['chunks']:>4} chunks  {f.get('doc_id') or '-':<28} {f['path']}"
                print(line + (f"  ERROR: {f['error']}" if f.get("error") else ""))
                ok &= f["status"] not in ("failed",)
            print(f"-> {rep['total_chunks']} chunks in {rep['elapsed_ms']} ms")
        print(json.dumps(client.get(f"{base}/health").json(), ensure_ascii=False))
    return 0 if ok else 1



def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--path", nargs="*", default=[], help="files or directories to ingest")
    ap.add_argument("--force", action="store_true", help="re-ingest even if unchanged")
    ap.add_argument("--delete", nargs="*", default=[], help="doc_ids to remove")
    ap.add_argument("--keyword-only", action="store_true", help="skip the dense index (Quick-Search-only deployments)")
    ap.add_argument("--api", default=None, help="send to the running service instead of writing the index directly")
    ap.add_argument("--profile", default=None)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    if args.api:
        if args.force or args.keyword_only:
            ap.error("--force / --keyword-only apply to direct ingestion only (the service decides)")
        sys.exit(run_api(args))
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    settings = load_settings(args.config, profile=args.profile)
    use_dense = settings.ai_modes_enabled and not args.keyword_only
    kb = KnowledgeBase(settings, build_embedder(settings.embedder) if use_dense else None)
    for doc_id in args.delete:
        print(json.dumps({"deleted": doc_id, "found": kb.delete_document(doc_id)}, ensure_ascii=False))
    for path in args.path:
        report = kb.ingest_path(path, force=args.force)
        for f in report.files:
            line = f"{f.status:<9} {f.chunks:>4} chunks  {f.doc_id or '-':<28} {f.path}"
            print(line + (f"  ERROR: {f.error}" if f.error else ""))
        print(f"-> {report.total_chunks} chunks in {report.elapsed_ms} ms")
    print(json.dumps(kb.stats()))


if __name__ == "__main__":
    main()
