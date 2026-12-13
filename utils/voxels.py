"""Voxel keys (one int64 per voxel) and free-space carving along depth rays."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

OFF = 1 << 20  # offset so negative voxel coords pack into one int64 key


def pack_keys(ijk: np.ndarray) -> np.ndarray:
    """(N,3) int voxel coords -> (N,) int64 keys (21 bits per axis)."""
    ijk = ijk.astype(np.int64) + OFF
    return (ijk[:, 0] << 42) | (ijk[:, 1] << 21) | ijk[:, 2]


def unpack_keys(keys: np.ndarray) -> np.ndarray:
    m = (1 << 21) - 1
    return np.stack([(keys >> 42) & m, (keys >> 21) & m, keys & m], axis=1) - OFF


def free_keys_of_frame(depth_png: Path, R, c, intr, voxel, dmin, dmax, stride) -> np.ndarray:
    """Space carving: voxels strictly in front of the depth surface along camera rays are empty."""
    D = np.asarray(Image.open(depth_png)).astype(np.float32) / 1000.0
    fx, fy, cx, cy = intr
    v, u = np.mgrid[stride // 2:D.shape[0]:stride, stride // 2:D.shape[1]:stride]
    d = D[v, u].ravel()
    u, v = u.ravel(), v.ravel()
    ok = (d > dmin) & (d <= dmax)
    u, v, d = u[ok], v[ok], d[ok]
    rays = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones_like(d)], axis=1)  # z = 1 in camera
    stop = d - 1.5 * voxel  # stay clear of the surface voxel itself
    t = np.arange(dmin, dmax, voxel / 2, dtype=np.float32)
    keep = t[None, :] < stop[:, None]  # (rays, steps)
    ri, si = np.nonzero(keep)
    pts_cam = rays[ri] * t[si, None]
    pts = pts_cam @ R.T + c
    return np.unique(pack_keys(np.floor(pts / voxel)))
