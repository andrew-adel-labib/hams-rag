"""Hybrid retrieval backbone shared by Smart AI Search and Interactive AI Search.

    query -> [BM25 top-k  ||  dense top-k]   (run concurrently)
          -> Reciprocal Rank Fusion -> top rerank_top_k
          -> cross-encoder rerank -> calibrated relevance
          -> abstention gate (top relevance < tau  => "not found", LLM is skipped)
          -> context assembly under a token budget (sentence-level trimming)

``rank()`` exposes every ablation (bm25 / dense / hybrid / hybrid_rerank) for
``benchmark_retrieval.py``, so the benchmark measures exactly the serving code.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Literal

from ..config import Settings
from ..index.chunk_store import ChunkStore
from ..index.dense import DenseIndex
from ..index.keyword import KeywordIndex
from ..ingest.chunker import split_sentences
from ..models.reranker import Reranker, calibrated
from ..schema import Chunk
from ..text.analyzer import analyze, query_terms
from ..utils.cache import TTLCache
from ..utils.timing import StageTimer

RankMode = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]


def rrf_fuse(ranked: dict[str, list[str]], weights: dict[str, float], k: int = 60) -> list[tuple[str, float]]:
    """Weighted Reciprocal Rank Fusion. Ties are broken by best individual rank, then id."""
    scores: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    for name, ids in ranked.items():
        w = weights.get(name, 1.0)
        for rank, cid in enumerate(ids, start=1):
            scores[cid] = scores.get(cid, 0.0) + w / (k + rank)
            best_rank[cid] = min(best_rank.get(cid, rank), rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], best_rank[kv[0]], kv[0]))


def estimate_tokens(text: str) -> int:
    """XLM-R/Qwen-ish estimate: Arabic words split into more sub-tokens than English."""
    words = text.split()
    arabic = sum(1 for w in words if any("\u0600" <= ch <= "\u06ff" for ch in w))
    return int(1.8 * arabic + 1.3 * (len(words) - arabic)) + 1


def trim_to_budget(text: str, query_stems: set[str], budget: int) -> str:
    """Keep whole sentences: the first one, then those sharing query stems, in original order."""
    if estimate_tokens(text) <= budget:
        return text
    sentences = split_sentences(text)
    scored = sorted(range(len(sentences)),
                    key=lambda i: (-(len(query_stems & set(analyze(sentences[i]).stems))), i))
    keep, used = {0}, estimate_tokens(sentences[0]) if sentences else 0
    for i in scored:
        if i in keep:
            continue
        t = estimate_tokens(sentences[i])
        if used + t > budget:
            continue
        keep.add(i)
        used += t
    return " … ".join(sentences[i] for i in sorted(keep))


@dataclass
class Candidate:
    chunk: Chunk
    fused_score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None
    rerank_logit: float | None = None
    relevance: float | None = None
    context_text: str = ""


@dataclass
class RetrievalResult:
    query: str
    candidates: list[Candidate] = field(default_factory=list)  # reranked, before the gate
    selected: list[Candidate] = field(default_factory=list)    # what goes to the LLM
    abstain: bool = False
    top_relevance: float = 0.0


class HybridRetriever:
    def __init__(self, keyword: KeywordIndex, dense: DenseIndex | None, store: ChunkStore,
                 reranker: Reranker | None, settings: Settings):
        self.keyword, self.dense, self.store, self.reranker = keyword, dense, store, reranker
        self.settings = settings
        self.cfg = settings.retrieval
        self._qvec_cache = TTLCache(max_items=4096, ttl_s=3600)

    # ------------------------------------------------------------------ legs
    def _bm25(self, query: str, k: int) -> list[str]:
        qs = self.settings.quick_search
        return [h.chunk_id for h in self.keyword.search(query_terms(query), k, qs.boosts, qs.phrase_slop)]

    def _dense(self, query: str, k: int) -> list[str]:
        if self.dense is None:
            return []
        key = (self.dense.embedder.model_id, query)
        vec = self._qvec_cache.get(key)
        if vec is None:
            vec = self.dense.embedder.embed([query])[0]
            self._qvec_cache.set(key, vec)
        return [h.chunk_id for h in self.dense.search_vector(vec, k)]

    # ------------------------------------------------------------------ main entry
    async def retrieve(self, query: str, timer: StageTimer | None = None, *, rerank: bool = True,
                       bm25_k: int | None = None, dense_k: int | None = None,
                       rerank_k: int | None = None, final_k: int | None = None) -> RetrievalResult:
        timer = timer or StageTimer()
        bm25_k, dense_k = bm25_k or self.cfg.bm25_top_k, dense_k or self.cfg.dense_top_k
        rerank_k, final_k = rerank_k or self.cfg.rerank_top_k, final_k or self.cfg.final_top_k

        with timer.stage("retrieval"):
            bm25_ids, dense_ids = await asyncio.gather(
                asyncio.to_thread(self._bm25, query, bm25_k),
                asyncio.to_thread(self._dense, query, dense_k),
            )
            fused = rrf_fuse({"bm25": bm25_ids, "dense": dense_ids},
                             {"bm25": self.cfg.bm25_weight, "dense": self.cfg.dense_weight}, self.cfg.rrf_k)
            fused = fused[:rerank_k]
            chunks = self.store.get_chunks(cid for cid, _ in fused)
            b_rank = {cid: i + 1 for i, cid in enumerate(bm25_ids)}
            d_rank = {cid: i + 1 for i, cid in enumerate(dense_ids)}
            cands = [Candidate(chunks[cid], s, b_rank.get(cid), d_rank.get(cid)) for cid, s in fused if cid in chunks]
        timer.mark("time_to_first_result")

        result = RetrievalResult(query=query)
        if not cands:
            result.abstain = True
            return result
        if rerank and self.reranker is not None:
            with timer.stage("rerank"):
                logits = await asyncio.to_thread(self.reranker.score, query, [c.chunk.embedding_text() for c in cands])
                probs = calibrated(logits, self.settings.reranker)
                for c, lg, p in zip(cands, logits, probs):
                    c.rerank_logit, c.relevance = lg, p
                cands.sort(key=lambda c: -(c.relevance or 0.0))
            result.top_relevance = cands[0].relevance or 0.0
            result.abstain = result.top_relevance < self.settings.reranker.abstain_threshold
        result.candidates = cands
        if not result.abstain:
            result.selected = self._assemble(query, cands, final_k)
        return result

    def _assemble(self, query: str, cands: list[Candidate], final_k: int) -> list[Candidate]:
        stems = set(analyze(query).stems)
        out, used = [], 0
        for c in cands:
            if len(out) >= final_k:
                break
            if c.relevance is not None and c.relevance < self.cfg.keep_min_relevance and out:
                break
            text = trim_to_budget(c.chunk.text, stems, self.cfg.per_chunk_token_budget)
            t = estimate_tokens(text)
            if out and used + t > self.cfg.context_token_budget:
                continue
            c.context_text = text
            out.append(c)
            used += t
        return out

    # ------------------------------------------------------------------ evaluation helper
    async def rank(self, query: str, mode: RankMode, k: int = 20) -> list[str]:
        if mode == "bm25":
            return await asyncio.to_thread(self._bm25, query, k)
        if mode == "dense":
            return await asyncio.to_thread(self._dense, query, k)
        if mode == "hybrid":
            res = await self.retrieve(query, rerank=False, rerank_k=max(k, self.cfg.rerank_top_k))
            return [c.chunk.chunk_id for c in res.candidates][:k]
        res = await self.retrieve(query, rerank=True, rerank_k=max(k, self.cfg.rerank_top_k))
        return [c.chunk.chunk_id for c in res.candidates][:k]
