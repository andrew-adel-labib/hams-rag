"""Retrieval metrics (binary relevance) and statistics.

Recall@k  = |relevant ∩ top-k| / |relevant|      (several positives per query are common)
HitRate@k = 1 if any relevant chunk is in the top k
MRR@k     = 1 / rank of the first relevant chunk (0 if none in top k)
nDCG@k    = DCG / ideal DCG with binary gains
Bootstrap confidence intervals and a paired bootstrap test for before/after comparisons.
"""
from __future__ import annotations

import math
import random
from collections.abc import Sequence

KS = (1, 5, 10, 20)


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant) if relevant else 0.0


def hit_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    return 1.0 if set(ranked[:k]) & relevant else 0.0


def mrr_at_k(ranked: Sequence[str], relevant: set[str], k: int = 10) -> float:
    for i, cid in enumerate(ranked[:k], start=1):
        if cid in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: set[str], k: int = 10) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, cid in enumerate(ranked[:k], start=1) if cid in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def query_metrics(ranked: Sequence[str], relevant: set[str]) -> dict[str, float]:
    m = {f"recall@{k}": recall_at_k(ranked, relevant, k) for k in KS}
    m.update({f"hit@{k}": hit_at_k(ranked, relevant, k) for k in KS})
    m["mrr@10"] = mrr_at_k(ranked, relevant, 10)
    m["ndcg@10"] = ndcg_at_k(ranked, relevant, 10)
    return m


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def bootstrap_ci(values: Sequence[float], n: int = 1000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    vals = list(values)
    means = sorted(mean([rng.choice(vals) for _ in vals]) for _ in range(n))
    return (means[int(n * alpha / 2)], means[min(n - 1, int(n * (1 - alpha / 2)))])


def paired_bootstrap(before: Sequence[float], after: Sequence[float], n: int = 2000, seed: int = 0) -> dict:
    """Two-sided paired bootstrap on per-query differences (after - before)."""
    diffs = [b - a for a, b in zip(before, after)]
    if not diffs:
        return {"delta": float("nan"), "ci": (float("nan"), float("nan")), "p_value": float("nan")}
    rng = random.Random(seed)
    observed = mean(diffs)
    centered = [d - observed for d in diffs]
    boots = [mean([rng.choice(centered) for _ in diffs]) for _ in range(n)]
    p = (sum(1 for b in boots if abs(b) >= abs(observed)) + 1) / (n + 1)
    return {"delta": observed, "ci": bootstrap_ci(diffs, n=n, seed=seed), "p_value": p}


def aggregate(per_query: list[dict], keys: Sequence[str] | None = None, with_ci: bool = True) -> dict:
    if not per_query:
        return {"n": 0}
    keys = keys or [k for k in per_query[0] if isinstance(per_query[0][k], (int, float))]
    out = {"n": len(per_query)}
    for k in keys:
        vals = [q[k] for q in per_query if k in q]
        out[k] = round(mean(vals), 4)
        if with_ci and k in ("recall@5", "mrr@10", "ndcg@10"):
            lo, hi = bootstrap_ci(vals)
            out[f"{k}_ci95"] = [round(lo, 4), round(hi, 4)]
    return out
