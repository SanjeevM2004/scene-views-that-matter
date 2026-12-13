"""Camera projection and the depth-based visibility (occlusion) test.

A frame sees a voxel if its centre projects inside the image, lies in [dmin, dmax] metres,
and agrees with the depth map at that pixel within tol = tol_abs + voxel + tol_rel * z.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from utils.arkit import read_ply_vertices


def project(P, R, c, intr):
    """World points -> pixel u, v and depth z. R is camera-to-world, c the camera centre."""
    fx, fy, cx, cy = intr
    q = (P - c) @ R
    return q[..., 0] / q[..., 2] * fx + cx, q[..., 1] / q[..., 2] * fy + cy, q[..., 2]


def voxel_centres(verts: np.ndarray, voxel: float) -> np.ndarray:
    """Occupied voxel centres of a point set: v = floor(p / s), centre = (v + 0.5) s (sorted, unique)."""
    return (np.unique(np.floor(verts / voxel).astype(np.int64), axis=0) + 0.5) * voxel


def visibility(centres, D, R, c, intr, voxel, dmin=0.1, dmax=5.0, tol_abs=0.02, tol_rel=0.02):
    """Visibility of every voxel centre in one frame, keeping every intermediate.

    Returns dict z, u, v, d (depth at the pixel), front, inside, seen, hidden (boolean masks)."""
    fx, fy, cx, cy = intr
    H, W = D.shape
    q = (centres - c) @ R                      # world -> camera:  q = R^T (p - C)
    z = q[:, 2]
    front = (z > dmin) & (z < dmax)
    zs = np.where(front, z, 1.0)
    u = np.where(front, np.round(q[:, 0] / zs * fx + cx), -1).astype(np.int64)
    v = np.where(front, np.round(q[:, 1] / zs * fy + cy), -1).astype(np.int64)
    inside = front & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    d = np.zeros(len(centres))
    d[inside] = D[v[inside], u[inside]]
    tol = tol_abs + voxel + tol_rel * z
    valid = inside & (d > 0)
    return dict(z=z, u=u, v=v, d=d, front=front, inside=inside,
                seen=valid & (np.abs(z - d) < tol), hidden=valid & (z >= d + tol))


def frame_voxels(frames_dir: Path, mesh_path: Path, names, R_c2w, C, intr, voxel: float,
                 dmin: float, dmax: float, tol_abs: float, tol_rel: float):
    """Mesh-based, occlusion-aware visibility for every frame of a video (fast path of `visibility`).

    Returns (list of visible voxel indices per frame, number of scene voxels)."""
    centres = voxel_centres(read_ply_vertices(mesh_path), voxel)
    out = []
    for n, R, c, (fx, fy, cx, cy) in zip(names, R_c2w, C, intr):
        D = np.asarray(Image.open(frames_dir / "lowres_depth" / n)).astype(np.float32) / 1000.0
        H, W = D.shape
        Xc = (centres - c) @ R  # world -> camera (R is camera-to-world)
        z = Xc[:, 2]
        front = (z > dmin) & (z < dmax)
        idx = np.nonzero(front)[0]
        u = np.round(Xc[idx, 0] / z[idx] * fx + cx).astype(np.int64)
        v = np.round(Xc[idx, 1] / z[idx] * fy + cy).astype(np.int64)
        inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        idx, u, v = idx[inside], u[inside], v[inside]
        d = D[v, u]
        zi = z[idx]
        ok = (d > 0) & (np.abs(zi - d) < tol_abs + voxel + tol_rel * zi)
        out.append(idx[ok])
    return out, len(centres)
