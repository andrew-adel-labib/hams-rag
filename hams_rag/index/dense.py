"""Dense vector index on Qdrant (server, or embedded local mode for tests/CPU).

Implements the same ``Indexer`` protocol as the keyword index, so ingestion, deletion and
rebuilds stay consistent across all stores. A sidecar file records which embedding model
and dimension built the collection; querying with a different model fails loudly instead
of silently returning wrong neighbours.
"""
from __future__ import annotations

import atexit
import json
import threading
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import QdrantClient, models

from ..config import VectorStoreConfig
from ..models.embedder import Embedder
from ..schema import Chunk

_LOCAL_CLIENTS: dict[str, QdrantClient] = {}
_LOCAL_LOCK = threading.Lock()


def _client(cfg: VectorStoreConfig, local_path: Path) -> QdrantClient:
    if cfg.backend == "qdrant":
        return QdrantClient(url=cfg.url, timeout=30, prefer_grpc=False)
    # Embedded mode allows one client per folder per process: share it.
    with _LOCAL_LOCK:
        key = str(local_path)
        if key not in _LOCAL_CLIENTS:
            local_path.mkdir(parents=True, exist_ok=True)
            _LOCAL_CLIENTS[key] = QdrantClient(path=key)
        return _LOCAL_CLIENTS[key]


@atexit.register
def _close_local_clients() -> None:
    for client in _LOCAL_CLIENTS.values():
        try:
            client.close()
        except Exception:
            pass


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


@dataclass
class DenseHit:
    chunk_id: str
    doc_id: str
    score: float


class DenseIndex:
    def __init__(self, cfg: VectorStoreConfig, embedder: Embedder, local_path: Path, meta_dir: Path,
                 batch_size: int = 32):
        self.cfg, self.embedder, self.batch_size = cfg, embedder, batch_size
        self.client = _client(cfg, local_path)
        self.collection = cfg.collection
        self._meta_path = meta_dir / f"dense_meta_{cfg.collection}.json"
        self._ensure_collection()

    # ------------------------------------------------------------------ setup
    def _ensure_collection(self) -> None:
        if not self.client.collection_exists(self.collection):
            quant = None
            if self.cfg.int8_quantization:
                quant = models.ScalarQuantization(
                    scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8, always_ram=True))
            self.client.create_collection(
                self.collection,
                vectors_config=models.VectorParams(size=self.embedder.dim, distance=models.Distance.COSINE),
                hnsw_config=models.HnswConfigDiff(m=self.cfg.hnsw_m, ef_construct=self.cfg.hnsw_ef_construct),
                quantization_config=quant,
            )
            if self.cfg.backend == "qdrant":  # payload indexes only exist on the server
                self.client.create_payload_index(self.collection, "doc_id", models.PayloadSchemaType.KEYWORD)
            self._write_meta()
        else:
            self._check_meta()

    def _write_meta(self) -> None:
        self._meta_path.parent.mkdir(parents=True, exist_ok=True)
        self._meta_path.write_text(json.dumps({"model_id": self.embedder.model_id, "dim": self.embedder.dim}))

    def _check_meta(self) -> None:
        if not self._meta_path.exists():
            self._write_meta()
            return
        meta = json.loads(self._meta_path.read_text())
        if meta.get("model_id") != self.embedder.model_id or meta.get("dim") != self.embedder.dim:
            raise RuntimeError(
                f"Collection '{self.collection}' was built with {meta}, but the configured embedder is "
                f"{self.embedder.model_id} (dim {self.embedder.dim}). Rebuild with scripts/build_index.py "
                "or use another collection name.")

    # ------------------------------------------------------------------ Indexer protocol
    def replace_documents(self, doc_ids: Iterable[str], chunks: Iterable[Chunk]) -> int:
        for doc_id in doc_ids:
            self.delete_document(doc_id)
        chunks = list(chunks)
        for i in range(0, len(chunks), self.batch_size):
            batch = chunks[i : i + self.batch_size]
            vectors = self.embedder.embed([c.embedding_text() for c in batch])
            self.client.upsert(self.collection, points=[
                models.PointStruct(id=point_id(c.chunk_id), vector=v.tolist(),
                                   payload={"chunk_id": c.chunk_id, "doc_id": c.doc_id, "language": c.language})
                for c, v in zip(batch, vectors)
            ])
        return len(chunks)

    def delete_document(self, doc_id: str) -> None:
        self.client.delete(self.collection, points_selector=models.FilterSelector(filter=models.Filter(
            must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))])))

    def reset(self) -> None:
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self._meta_path.unlink(missing_ok=True)
        self._ensure_collection()

    # ------------------------------------------------------------------ search
    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count

    def search_vector(self, vector, top_k: int) -> list[DenseHit]:
        params = None
        if self.cfg.backend == "qdrant":  # embedded mode is exact search; params do not apply
            params = models.SearchParams(
                hnsw_ef=self.cfg.hnsw_ef,
                quantization=models.QuantizationSearchParams(rescore=True, oversampling=self.cfg.oversampling)
                if self.cfg.int8_quantization else None,
            )
        res = self.client.query_points(self.collection, query=list(map(float, vector)), limit=top_k,
                                       search_params=params, with_payload=True)
        return [DenseHit(p.payload["chunk_id"], p.payload["doc_id"], float(p.score)) for p in res.points]

    def search(self, query: str, top_k: int) -> list[DenseHit]:
        return self.search_vector(self.embedder.embed([query])[0], top_k)
