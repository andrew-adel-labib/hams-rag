"""Reranker score calibration and abstention-threshold selection (numpy only).

* ``fit_platt``: fits sigmoid(a*s + b) to (logit, label) pairs by Newton's method on the
  log-loss (Platt scaling; temperature scaling is the special case b=0).
* ``expected_calibration_error``: ECE with equal-width bins.
* ``choose_abstain_threshold``: picks tau that maximizes F1 for detecting UNANSWERABLE
  questions from their top-1 calibrated score, subject to a cap on wrongly abstaining on
  answerable questions (default 5%).
"""
from __future__ import annotations

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def fit_platt(logits, labels, iters: int = 100, l2: float = 1e-4) -> tuple[float, float]:
    s = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    a, b = 1.0, 0.0
    for _ in range(iters):
        p = sigmoid(a * s + b)
        g = np.array([np.sum((p - y) * s) + l2 * a, np.sum(p - y)])
        w = p * (1 - p)
        h = np.array([[np.sum(w * s * s) + l2, np.sum(w * s)], [np.sum(w * s), np.sum(w) + 1e-9]])
        step = np.linalg.solve(h, g)
        a, b = a - step[0], b - step[1]
        if np.max(np.abs(step)) < 1e-8:
            break
    return float(a), float(b)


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
