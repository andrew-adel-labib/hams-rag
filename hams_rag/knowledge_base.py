"""Knowledge base: ingestion orchestration across the chunk store and every index.

Ingestion is idempotent:
* the file hash is compared with the stored one, so unchanged files are skipped;
* a changed file replaces all of its chunks (store + every index) under the same doc_id;
* ``rebuild`` regenerates the derived indexes from the chunk store.

Indexes register through the small ``Indexer`` protocol. The keyword index is the only
one in step 2; the dense Qdrant index plugs in at step 3 without changing callers.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Protocol

from .config import Settings
from .index.chunk_store import ChunkStore
from .index.dense import DenseIndex
from .index.keyword import KeywordIndex
from .ingest.chunker import chunk_document
from .ingest.loaders import SUPPORTED_EXTENSIONS, file_sha256, load_document
from .schema import Chunk, IngestFileResult, IngestReport

log = logging.getLogger(__name__)


class Indexer(Protocol):
    def replace_documents(self, doc_ids: Iterable[str], chunks: Iterable[Chunk]) -> int: ...
    def delete_document(self, doc_id: str) -> None: ...
    def reset(self) -> None: ...


class KnowledgeBase:
    """Chunk store + keyword index (always) + dense index (when an embedder is given)."""

    def __init__(self, settings: Settings, embedder=None):
        self.settings = settings
        self.store = ChunkStore(settings.paths.chunk_store)
        self.keyword = KeywordIndex(settings.paths.keyword_index)
        self.indexers: list[Indexer] = [self.keyword]
        self.dense: DenseIndex | None = None
        if embedder is not None:
            self.dense = DenseIndex(settings.vector_store, embedder, settings.paths.qdrant_local,
                                    settings.paths.index_dir, settings.ingestion.embed_batch_size)
            self.indexers.append(self.dense)

    # ------------------------------------------------------------------ ingestion
    def ingest_file(self, path: Path, force: bool = False) -> IngestFileResult:
        path = Path(path)
        if path.suffix.lower() not in self.settings.ingestion.allowed_extensions:
            return IngestFileResult(path=str(path), status="skipped", error="unsupported extension")
        try:
            doc = load_document(path, mixed_threshold=self.settings.ingestion.doc_mixed_threshold)
            sha = file_sha256(path)
            previous = self.store.document_sha(doc.doc_id)
            if previous == sha and not force:
                return IngestFileResult(path=str(path), doc_id=doc.doc_id, status="unchanged")
            chunks = chunk_document(doc, self.settings.chunking)
            if not chunks:
                raise ValueError("document produced no chunks")
            # Indexes first, store last: if indexing fails the hash is not recorded, so a
            # retry re-ingests instead of skipping the file as "unchanged".
            for indexer in self.indexers:
                indexer.replace_documents([doc.doc_id], chunks)
            self.store.upsert_document(doc.doc_id, doc.title, doc.source, doc.language, sha, chunks)
            status = "updated" if previous else "added"
            return IngestFileResult(path=str(path), doc_id=doc.doc_id, status=status, chunks=len(chunks))
        except Exception as exc:  # one bad file must not abort a batch
            log.exception("Failed to ingest %s", path)
            return IngestFileResult(path=str(path), status="failed", error=f"{type(exc).__name__}: {exc}")

    def ingest_path(self, path: Path, force: bool = False) -> IngestReport:
        t0 = time.perf_counter()
        path = Path(path)
        files = (
            sorted(p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)
            if path.is_dir()
            else [path]
        )
        results = [self.ingest_file(f, force=force) for f in files]
        return IngestReport(
            files=results,
            total_chunks=sum(r.chunks for r in results),
            elapsed_ms=round((time.perf_counter() - t0) * 1000, 1),
        )

    def delete_document(self, doc_id: str) -> bool:
        for indexer in self.indexers:
            indexer.delete_document(doc_id)
        return self.store.delete_document(doc_id)

    # ------------------------------------------------------------------ maintenance
    def reset(self) -> None:
        self.store.clear()
        for indexer in self.indexers:
            indexer.reset()

    def rebuild_keyword_index(self, batch_size: int = 2000) -> int:
        self.keyword.reset()
        total, batch = 0, []
        for chunk in self.store.iter_chunks():
            batch.append(chunk)
            if len(batch) >= batch_size:
                total += self.keyword.replace_documents([], batch)
                batch = []
        if batch:
            total += self.keyword.replace_documents([], batch)
        return total

    def rebuild_dense_index(self, batch_size: int = 256) -> int:
        if self.dense is None:
            raise RuntimeError("no embedder configured")
        self.dense.reset()
        total, batch = 0, []
        for chunk in self.store.iter_chunks():
            batch.append(chunk)
            if len(batch) >= batch_size:
                total += self.dense.replace_documents([], batch)
                batch = []
        if batch:
            total += self.dense.replace_documents([], batch)
        return total

    def stats(self) -> dict:
        out = {
            "documents": len(self.store.list_documents()),
            "chunks": self.store.count_chunks(),
            "keyword_index_docs": self.keyword.num_docs(),
            "kb_version": self.store.kb_version(),
        }
        if self.dense is not None:
            out["dense_index_points"] = self.dense.count()
            out["dense_collection"] = self.dense.collection
        return out
