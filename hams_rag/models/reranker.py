"""Cross-encoder reranking backends.

* ``TEIReranker``     production: TEI ``/rerank`` serving the (fine-tuned) bge-reranker-v2-m3.
* ``LocalReranker``   sentence-transformers CrossEncoder in-process.
* ``LexicalReranker`` deterministic stem-overlap scorer for tests / the CPU mock profile.

Every backend returns RAW logits; ``calibrated()`` maps them to probabilities with the Platt
parameters fitted on validation data. The calibrated score is the citation ``relevance`` and
drives the abstention gate.
"""
from __future__ import annotations

import math
from typing import Protocol

import httpx
import numpy as np

from ..calibration import sigmoid
from ..config import RerankerConfig
from ..text.analyzer import analyze
from ..text.normalize import normalize_for_dense


class Reranker(Protocol):
    model_id: str

    def score(self, query: str, passages: list[str]) -> list[float]: ...


class TEIReranker:
    def __init__(self, cfg: RerankerConfig):
        self.model_id = cfg.model
        self._client = httpx.Client(base_url=cfg.url, timeout=cfg.timeout_s)

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        resp = self._client.post("/rerank", json={
            "query": normalize_for_dense(query),
            "texts": [normalize_for_dense(p) for p in passages],
            "raw_scores": True, "truncate": True,
        })
        resp.raise_for_status()
        out = [0.0] * len(passages)
        for item in resp.json():
            out[item["index"]] = float(item["score"])
        return out


class LocalReranker:
    def __init__(self, cfg: RerankerConfig, device: str | None = None):
        from sentence_transformers import CrossEncoder

        self.model_id = cfg.model
        self._model = CrossEncoder(cfg.model, max_length=cfg.max_length, device=device)
        from .embedder import use_half

        module = self._model if hasattr(self._model, "half") else self._model.model
        if use_half(cfg.dtype, getattr(module, "device", device)):
            module.half()

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        pairs = [(normalize_for_dense(query), normalize_for_dense(p)) for p in passages]
        # activation_fn=Identity keeps raw logits (sentence-transformers >= 4)
        try:
            import torch

            scores = self._model.predict(pairs, batch_size=32, activation_fn=torch.nn.Identity())
        except TypeError:
            scores = self._model.predict(pairs, batch_size=32)
        return [float(s) for s in np.asarray(scores).reshape(-1)]


class LexicalReranker:
    """Logit = 8 * (fraction of query stems found in passage) - 4. Tests only."""

    model_id = "lexical-overlap"

    def score(self, query: str, passages: list[str]) -> list[float]:
        q = analyze(query)
        wanted = set(q.stems) | set(q.codes)
        if not wanted:
            return [-4.0] * len(passages)
        out = []
        for p in passages:
            a = analyze(p)
            have = set(a.stems) | set(a.codes)
            frac = len(wanted & have) / len(wanted)
            out.append(8.0 * frac - 4.0 + 0.01 * math.log1p(len(have)))
        return out


def build_reranker(cfg: RerankerConfig) -> Reranker:
    if cfg.backend == "tei":
        return TEIReranker(cfg)
    if cfg.backend == "local":
        return LocalReranker(cfg)
    return LexicalReranker()


def calibrated(logits: list[float], cfg: RerankerConfig) -> list[float]:
    return [float(x) for x in sigmoid(cfg.calib_a * np.asarray(logits, dtype=np.float64) + cfg.calib_b)]
