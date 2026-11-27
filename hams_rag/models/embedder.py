"""Embedding backends behind one interface.

* ``TEIEmbedder``   production: HF Text-Embeddings-Inference serving the (fine-tuned) BGE-M3.
* ``LocalEmbedder`` sentence-transformers in-process (training eval, CPU-full profile).
* ``HashEmbedder``  deterministic bag-of-stems hashing, for tests and the CPU mock profile.

All backends apply the LIGHT normalization (dense models keep real orthography) and return
L2-normalized float32 vectors, optionally Matryoshka-truncated to ``dim``.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from typing import Protocol

import httpx
import numpy as np

from ..config import EmbedderConfig
from ..text.analyzer import analyze
from ..text.normalize import normalize_for_dense


class Embedder(Protocol):
    model_id: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


def _post(vecs: np.ndarray, dim: int) -> np.ndarray:
    vecs = np.asarray(vecs, dtype=np.float32)
    if dim and vecs.shape[1] > dim:  # Matryoshka truncation, then re-normalize
        vecs = vecs[:, :dim]
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.clip(norms, 1e-12, None)


class TEIEmbedder:
    def __init__(self, cfg: EmbedderConfig):
        self.cfg = cfg
        self.model_id = f"{cfg.model}@{cfg.revision}"
        self.dim = cfg.dim
        self._client = httpx.Client(base_url=cfg.url, timeout=cfg.timeout_s)

    def embed(self, texts: list[str]) -> np.ndarray:
        payload = {"inputs": [normalize_for_dense(t) for t in texts], "normalize": True, "truncate": True}
        resp = self._client.post("/embed", json=payload)
        resp.raise_for_status()
        return _post(np.array(resp.json()), self.dim)


def use_half(dtype: str, device) -> bool:
    """FP16 for local models: always when asked, by default ("auto") only on CUDA, like TEI."""
    return dtype == "float16" or (dtype == "auto" and str(device).startswith("cuda"))


class LocalEmbedder:
    def __init__(self, cfg: EmbedderConfig, device: str | None = None):
        from sentence_transformers import SentenceTransformer  # heavy import, lazy

        self.cfg = cfg
        self.model_id = f"{cfg.model}@{cfg.revision}"
        self.dim = cfg.dim
        self._model = SentenceTransformer(cfg.model, revision=cfg.revision, device=device)
        self._model.max_seq_length = cfg.max_length
        if use_half(cfg.dtype, self._model.device):
            self._model.half()

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode([normalize_for_dense(t) for t in texts], batch_size=32,
                                  normalize_embeddings=True, convert_to_numpy=True)
        return _post(vecs, self.dim)


class HashEmbedder:
    """Feature-hashed bag of Light10/Snowball stems. Lexical, not semantic: only for tests."""

    def __init__(self, cfg: EmbedderConfig):
        self.model_id = "hash-embedder"
        self.dim = cfg.dim or 256

    @staticmethod
    @lru_cache(maxsize=100_000)
    def _bucket(token: str, dim: int) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest(), "little")
        return h % dim, (1.0 if (h >> 63) & 1 else -1.0)

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            a = analyze(text)
            for tok in a.stems + a.codes:
                j, sign = self._bucket(tok, self.dim)
                out[i, j] += sign
        return _post(out + 1e-6, self.dim)


def build_embedder(cfg: EmbedderConfig) -> Embedder:
    if cfg.backend == "tei":
        return TEIEmbedder(cfg)
    if cfg.backend == "local":
        return LocalEmbedder(cfg)
    return HashEmbedder(cfg)
