"""Reranker score calibration and abstention-threshold selection (numpy only).

* ``fit_platt``: fits sigmoid(a*s + b) to (logit, label) pairs (Platt scaling with Platt's smoothed
  targets, Newton's method with backtracking, so it converges even on separable data).
* ``expected_calibration_error``: ECE with equal-width bins.
* ``choose_abstain_threshold``: picks tau that maximizes F1 for detecting UNANSWERABLE
  questions from their top-1 calibrated score, subject to a cap on wrongly abstaining on
  answerable questions (default 5%).
"""
from __future__ import annotations

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def fit_platt(logits, labels, iters: int = 100, sigma: float = 1e-12) -> tuple[float, float]:
    """Platt scaling, robust version (Platt 1999 targets; Newton + backtracking, Lin, Lin & Weng 2007).

    Labels are smoothed to Platt's targets (N+ + 1)/(N+ + 2) and 1/(N- + 2), so the optimum is finite
    even when positives and negatives are perfectly separated (common for a good reranker on in-domain
    data). Each Newton step is accepted only if it decreases the loss (Armijo backtracking), so the
    iteration cannot diverge.
    """
    s = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    n_pos = float(np.sum(y > 0))
    n_neg = float(len(y) - n_pos)
    t = np.where(y > 0, (n_pos + 1.0) / (n_pos + 2.0), 1.0 / (n_neg + 2.0))

    def loss(a: float, b: float) -> float:
        z = a * s + b
        return float(np.sum(np.logaddexp(0.0, z) - t * z))

    a, b = 0.0, float(np.log((n_pos + 1.0) / (n_neg + 1.0)))
    f = loss(a, b)
    for _ in range(iters):
        p = sigmoid(a * s + b)
        g = np.array([np.sum((p - t) * s), np.sum(p - t)])
        if np.max(np.abs(g)) < 1e-5:
            break
        w = p * (1.0 - p)
        h = np.array([[np.sum(w * s * s) + sigma, np.sum(w * s)], [np.sum(w * s), np.sum(w) + sigma]])
        d = np.linalg.solve(h, g)
        decrease = float(g @ d)
        step = 1.0
        while step >= 1e-10:
            na, nb = a - step * d[0], b - step * d[1]
            nf = loss(na, nb)
            if nf <= f - 1e-4 * step * decrease:
                break
            step /= 2.0
        else:
            break                                    # no descent possible: (a, b) is optimal to precision
        a, b, f = na, nb, nf
    return float(a), float(b)


def plausible_platt(a: float, b: float, logits) -> bool:
    """Reject a fit that would make the calibrated scores useless (non-finite, inverted, or a step function)."""
    s = np.asarray(logits, dtype=np.float64)
    if not (np.isfinite(a) and np.isfinite(b)) or a <= 0:
        return False
    spread = float(np.percentile(s, 99) - np.percentile(s, 1)) if len(s) else 0.0
    return a * spread < 200                         # sigmoid stays graded across the observed logit range


def expected_calibration_error(probs, labels, n_bins: int = 10) -> float:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if mask.any():
            ece += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(ece)


def choose_abstain_threshold(answerable_top, unanswerable_top, max_false_abstain: float = 0.05) -> dict:
    ans = np.asarray(answerable_top, dtype=np.float64)
    una = np.asarray(unanswerable_top, dtype=np.float64)
    best = {"threshold": 0.0, "f1": 0.0, "precision": 0.0, "recall": 0.0, "false_abstain_rate": 0.0}
    curve = []
    for tau in np.unique(np.concatenate([ans, una, [0.0, 1.0]])):
        tp = float(np.sum(una < tau))  # unanswerable correctly abstained
        fp = float(np.sum(ans < tau))  # answerable wrongly abstained
        fn = float(np.sum(una >= tau))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        far = fp / len(ans) if len(ans) else 0.0
        curve.append({"threshold": float(tau), "precision": prec, "recall": rec, "f1": f1, "false_abstain_rate": far})
        if far <= max_false_abstain and f1 > best["f1"]:
            best = {"threshold": float(tau), "f1": f1, "precision": prec, "recall": rec, "false_abstain_rate": far}
    best["curve"] = curve
    return best
