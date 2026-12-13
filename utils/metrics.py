"""Scores used by probes and evaluation."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def bits(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-label cross-entropy in bits."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log2(p) + (1 - y) * np.log2(1 - p))


def fscore(pred_pts, true_pts, tau):
    """F-score of two point sets with distance tolerance tau (metres)."""
    if len(pred_pts) == 0:
        return 0.0
    prec = (cKDTree(true_pts).query(pred_pts, distance_upper_bound=tau)[0] <= tau).mean()
    rec = (cKDTree(pred_pts).query(true_pts, distance_upper_bound=tau)[0] <= tau).mean()
    return 0.0 if prec + rec == 0 else float(2 * prec * rec / (prec + rec))


def average_precision(score: np.ndarray, y: np.ndarray) -> float:
    """Area under the precision-recall curve of occupied (y = 1) voxels; threshold-free.
    Ties are handled like sklearn: one point per distinct score. A hard 0/1 predictor gets
    AP = recall * precision_at_1 + (1 - recall) * base_rate."""
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-score, kind="stable")
    s, t = score[order], y[order]
    tp, fp = np.cumsum(t), np.cumsum(1 - t)
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]   # last index of each distinct score
    tp, fp = tp[last], fp[last]
    prec, rec = tp / (tp + fp), tp / tp[-1]
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def k_star(ks, curve, thr=0.95):
    """First k in ks whose curve value reaches thr (None if never)."""
    hit = [k for k, c in zip(ks, curve) if c >= thr]
    return hit[0] if hit else None
