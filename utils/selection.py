"""View selection on the frame x voxel incidence matrix.

Coverage f(S) = |voxels seen by S| / |voxels seen by all frames| is monotone submodular, so greedy
"pick the frame that adds the most new voxels" is within (1 - 1/e) of optimal at every k.
"""
from __future__ import annotations

import heapq

import numpy as np
import scipy.sparse as sp


def incidence(vox_sets: list[np.ndarray]) -> sp.csr_matrix:
    """Binary frames x voxels matrix over the voxels seen by at least one frame."""
    all_keys, inv = np.unique(np.concatenate(vox_sets), return_inverse=True)
    rows = np.repeat(np.arange(len(vox_sets)), [len(s) for s in vox_sets])
    M = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, inv)),
                      shape=(len(vox_sets), len(all_keys)))
    M.sum_duplicates()
    M.data[:] = 1.0
    return M


def set_coverage(M: sp.csr_matrix, frames: np.ndarray) -> float:
    covered = np.zeros(M.shape[1], dtype=bool)
    for i in frames:
        covered[M.indices[M.indptr[i]:M.indptr[i + 1]]] = True
    return covered.sum() / M.shape[1]


def coverage_curve(M: sp.csr_matrix, order: np.ndarray) -> np.ndarray:
    """f(first k frames of order) for k = 1..len(order)."""
    covered = np.zeros(M.shape[1], dtype=bool)
    total, curve = M.shape[1], []
    for i in order:
        covered[M.indices[M.indptr[i]:M.indptr[i + 1]]] = True
        curve.append(covered.sum() / total)
    return np.array(curve)


def greedy(M: sp.csr_matrix, k: int) -> np.ndarray:
    """Lazy greedy max coverage (exact same result as plain greedy, much faster)."""
    covered = np.zeros(M.shape[1], dtype=bool)
    gains = np.diff(M.indptr).astype(np.int64)
    heap = [(-g, i) for i, g in enumerate(gains)]
    heapq.heapify(heap)
    order = []
    while heap and len(order) < k:
        neg, i = heapq.heappop(heap)
        cols = M.indices[M.indptr[i]:M.indptr[i + 1]]
        g = int((~covered[cols]).sum())  # true current gain
        if heap and g < -heap[0][0]:  # stale: push back with updated gain
            heapq.heappush(heap, (-g, i))
            continue
        order.append(i)
        covered[cols] = True
    return np.array(order)


def greedy_dense(M: np.ndarray, k: int) -> list[int]:
    """Plain greedy on a dense boolean frames x voxels matrix (small rooms / plotting)."""
    u, order = np.zeros(M.shape[1], bool), []
    for _ in range(min(k, len(M))):
        j = int(np.argmax((M & ~u).sum(1))); order.append(j); u |= M[j]
    return order


def fps_pose(R_c2w: np.ndarray, C: np.ndarray, k: int, dir_weight: float = 1.0) -> np.ndarray:
    """Farthest-point sampling on [camera centre, dir_weight * viewing direction]."""
    feat = np.concatenate([C, dir_weight * R_c2w[:, :, 2]], axis=1)  # z axis = viewing direction
    order = [int(np.argmin(np.linalg.norm(feat - feat.mean(0), axis=1)))]
    dist = np.linalg.norm(feat - feat[order[0]], axis=1)
    for _ in range(min(k, len(feat)) - 1):
        j = int(np.argmax(dist))
        order.append(j)
        dist = np.minimum(dist, np.linalg.norm(feat - feat[j], axis=1))
    return np.array(order)


def uniform_curve(M: sp.csr_matrix, k: int) -> np.ndarray:
    """Coverage of k frames evenly spaced in time (a fresh, non-nested set for every k)."""
    n = M.shape[0]
    return np.array([set_coverage(M, np.linspace(0, n - 1, m).round().astype(int))
                     for m in range(1, min(k, n) + 1)])


def k_needed(curve: np.ndarray, thr: float) -> int:
    """Smallest k (1-based) with curve >= thr, or -1 if never reached."""
    hit = np.nonzero(curve >= thr - 1e-9)[0]
    return int(hit[0]) + 1 if hit.size else -1
