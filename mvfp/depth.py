"""Depth geometry for experiment 1b (numpy + Pillow only, no torch).

Conventions
  * Manifest poses (scripts/prep_arkitscenes.py) are camera-to-world, OpenCV axes,
    already rotated by the scan's rot_k so that they match np.rot90(image, rot_k).
  * Raw ARKitScenes depth/confidence/intrinsics are in the UNROTATED sensor frame.
    All geometry here is done in that raw frame: unrotate_pose() undoes rot_k.
    Only per-cell outputs are rotated upright, to line up with the DINOv2 grid.
  * lowres_depth PNG: uint16 millimetres, z-depth along the optical axis, same
    file name as the lowres_wide frame. confidence PNG: 0 low, 1 medium, 2 high.
  * Cell grid: 32x32 raw pixels per cell. 256x192 raw -> 8x6 cells, which is the
    DINOv2 16x12 patch grid at 224x168 pooled 2x2 (28 px there = 32 px raw).
    Cells are returned upright (after np.rot90 by rot_k) and flattened row-major.
"""
import warnings
from pathlib import Path

import numpy as np
from PIL import Image

CELL = 32  # raw pixels per cell side


# ------------------------------------------------------------------ poses
def rot_z90(k: int) -> np.ndarray:
    """Rotation about the camera z axis by k * 90 degrees (same as mvfp.poses.rot_z90)."""
    c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][k % 4]
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def unrotate_pose(T: np.ndarray, k: int) -> np.ndarray:
    """Inverse of mvfp.poses.rotate_camera: manifest (upright) pose -> raw sensor pose."""
    out = np.array(T, dtype=np.float64).copy()
    out[:3, :3] = out[:3, :3] @ rot_z90(-k)
    return out


def pose_distance(Ta: np.ndarray, Tb: np.ndarray, alpha: float = 1.0) -> float:
    """Metres between centres + alpha * (1 - cos) between viewing directions."""
    return float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3]) + alpha * (1 - Ta[:3, 2] @ Tb[:3, 2]))


# ------------------------------------------------------------------ files
def frame_paths(root: Path, rel: str) -> dict:
    """Manifest frame path (…/<id>_frames/lowres_wide/<name>.png) -> sibling asset paths."""
    p = Path(root) / rel
    fdir = p.parent.parent
    return {"rgb": p, "depth": fdir / "lowres_depth" / p.name, "conf": fdir / "confidence" / p.name,
            "pincam": fdir / "lowres_wide_intrinsics" / f"{p.stem}.pincam"}


def read_pincam(path: Path):
    w, h, fx, fy, cx, cy = [float(x) for x in Path(path).read_text().split()[:6]]
    return int(w), int(h), fx, fy, cx, cy


def load_view(root: Path, rel: str, T_manifest, rot_k: int, dmax: float = 5.0, min_conf: int = 2) -> dict:
    """One view in the raw sensor frame: depth [H,W] metres, valid mask, K=(fx,fy,cx,cy), raw pose."""
    paths = frame_paths(root, rel)
    depth = np.asarray(Image.open(paths["depth"]), dtype=np.float32) / 1000.0
    w, h, fx, fy, cx, cy = read_pincam(paths["pincam"])
    H, W = depth.shape
    sx, sy = W / w, H / h                        # intrinsics are for the RGB size; rescale if depth differs
    valid = (depth > 0) & (depth <= dmax)
    has_conf = paths["conf"].is_file()
    if has_conf and min_conf > 0:
        conf = np.asarray(Image.open(paths["conf"]))
        valid &= conf >= min_conf
    return {"depth": depth, "valid": valid, "K": (fx * sx, fy * sy, cx * sx, cy * sy),
            "T": unrotate_pose(T_manifest, rot_k), "has_conf": has_conf}


def load_scan(rec: dict, root: Path, dmax: float = 5.0, min_conf: int = 2) -> list:
    return [load_view(root, rel, T, rec["rot_k"], dmax, min_conf) for rel, T in zip(rec["frames"], rec["poses"])]


# ------------------------------------------------------------------ projection
def sample_grid(H: int, W: int, stride: int):
    """Pixel centres sampled every `stride` pixels: rows [Hs], cols [Ws]."""
    return np.arange(stride // 2, H, stride), np.arange(stride // 2, W, stride)


def backproject(view: dict, stride: int = 2):
    """-> world points [Hs*Ws, 3], validity [Hs*Ws] on the stride grid (row-major), and (Hs, Ws)."""
    D, K, T = view["depth"], view["K"], view["T"]
    fx, fy, cx, cy = K
    rows, cols = sample_grid(*D.shape, stride)
    v, u = np.meshgrid(rows, cols, indexing="ij")
    d = D[v, u]
    pc = np.stack([(u - cx) / fx * d, (v - cy) / fy * d, d], -1).reshape(-1, 3)
    return pc @ T[:3, :3].T + T[:3, 3], view["valid"][v, u].reshape(-1), (len(rows), len(cols))


def project(Xw: np.ndarray, view: dict, zmin: float = 0.1, zmax: float = 5.0):
    """World points -> (inside frustum [P], z in this camera [P], measured depth there [P], depth valid [P])."""
    D, (fx, fy, cx, cy), T = view["depth"], view["K"], view["T"]
    H, W = D.shape
    pc = (Xw - T[:3, 3]) @ T[:3, :3]
    z = pc[:, 2]
    front = (z > zmin) & (z < zmax)
    zs = np.where(front, z, 1.0)
    ui = np.rint(fx * pc[:, 0] / zs + cx).astype(np.int64)
    vi = np.rint(fy * pc[:, 1] / zs + cy).astype(np.int64)
    inside = front & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    d = np.zeros(len(Xw), np.float32)
    ok = np.zeros(len(Xw), bool)
    d[inside] = D[vi[inside], ui[inside]]
    ok[inside] = view["valid"][vi[inside], ui[inside]]
    return inside, z, d, ok


def visibility(Xw: np.ndarray, view: dict, tol_abs: float = 0.02, tol_rel: float = 0.02, zmax: float = 5.0):
    """Occlusion-aware test (same rule as analysis/coverage_analysis.py).

    seen: the point projects into the view and its distance agrees with the view's
    measured depth within tol_abs + tol_rel * z. A nearer surface (occluder) or an
    invalid depth reading there means not seen. Returns (in_frustum [P], seen [P]).
    """
    inside, z, d, ok = project(Xw, view, zmax=zmax)
    return inside, ok & (np.abs(z - d) <= tol_abs + tol_rel * z)


# ------------------------------------------------------------------ cells
def to_cells(grid: np.ndarray, rot_k: int, per_cell: int) -> np.ndarray:
    """[Hs, Ws] array on the sample grid -> per-cell sums, upright, shape [rows, cols]."""
    g = np.rot90(grid, rot_k)
    R, C = g.shape[0] // per_cell, g.shape[1] // per_cell
    assert g.shape == (R * per_cell, C * per_cell), (g.shape, per_cell)
    return g.reshape(R, per_cell, C, per_cell).sum((1, 3))


def cell_depth(view: dict, rot_k: int) -> np.ndarray:
    """Median valid depth per CELL x CELL block, upright, [rows, cols]; NaN where no valid pixel."""
    D = np.rot90(np.where(view["valid"], view["depth"], np.nan), rot_k)
    R, C = D.shape[0] // CELL, D.shape[1] // CELL
    blocks = D[: R * CELL, : C * CELL].reshape(R, CELL, C, CELL).transpose(0, 2, 1, 3).reshape(R, C, -1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN cells -> NaN
        return np.nanmedian(blocks, axis=-1)


def cell_rays(K, T_raw: np.ndarray, H: int, W: int, rot_k: int) -> np.ndarray:
    """World rays through the centre of every CELL x CELL block, upright row-major order.

    K = (fx, fy, cx, cy) for the raw H x W image, T_raw = raw camera-to-world pose.
    Returns [rows*cols, 6]: origin (camera centre) and unit direction, in world coordinates.
    The order matches to_cells / cell_depth / the pooled DINOv2 patch grid.
    """
    fx, fy, cx, cy = K
    v = np.arange(H // CELL) * CELL + CELL / 2 - 0.5
    u = np.arange(W // CELL) * CELL + CELL / 2 - 0.5
    vv, uu = np.meshgrid(v, u, indexing="ij")
    d = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], -1)
    d = np.rot90(d / np.linalg.norm(d, axis=-1, keepdims=True), rot_k).reshape(-1, 3) @ T_raw[:3, :3].T
    return np.concatenate([np.broadcast_to(T_raw[:3, 3], d.shape), d], -1)


# ------------------------------------------------------------------ checks
def reprojection_error(src: dict, dst: dict, stride: int = 2, zmax: float = 5.0) -> np.ndarray:
    """|z_projected - measured depth| (m) for valid src points landing on valid dst pixels."""
    Xw, ok, _ = backproject(src, stride)
    inside, z, d, okd = project(Xw[ok], dst, zmax=zmax)
    m = inside & okd
    return np.abs(z[m] - d[m])


def scan_coverage(views: list, rot_k: int, targets, pool, subsets, stride: int = 2,
                  tol_abs: float = 0.02, tol_rel: float = 0.02, zmax: float = 5.0,
                  cell_min_valid: float = 0.25) -> dict:
    """Seen/unseen statistics of target views given context subsets of `pool`.

    subsets: list over K of list over reps of index arrays into `views` (each a subset of pool).
    Returns
      pix   [nK, reps, T, 3] int: valid pixels, unseen (occlusion-aware), outside every context frustum
      cells [nK, reps, T, rows*cols] int8: 1 unseen, 0 seen, -1 too few valid pixels
    A cell is unseen if at least half of its valid sample pixels are unseen.
    """
    pool = list(pool)
    pos = {v: i for i, v in enumerate(pool)}
    per_cell = CELL // stride
    nK, reps = len(subsets), len(subsets[0])
    pix, cells = None, None
    for ti, t in enumerate(targets):
        Xw, ok, (Hs, Ws) = backproject(views[t], stride)
        frus = np.zeros((len(pool), len(Xw)), bool)
        seen = np.zeros((len(pool), len(Xw)), bool)
        idx = np.nonzero(ok)[0]
        for c in pool:
            f, s = visibility(Xw[idx], views[c], tol_abs, tol_rel, zmax)
            frus[pos[c], idx], seen[pos[c], idx] = f, s
        n_valid_cell = to_cells(ok.reshape(Hs, Ws).astype(np.int32), rot_k, per_cell)
        if pix is None:
            pix = np.zeros((nK, reps, len(targets), 3), np.int64)
            cells = np.zeros((nK, reps, len(targets), n_valid_cell.size), np.int8)
        for ki in range(nK):
            for r in range(reps):
                rows = [pos[c] for c in subsets[ki][r]]
                unseen = ok & ~seen[rows].any(0)
                outside = ok & ~frus[rows].any(0)
                pix[ki, r, ti] = ok.sum(), unseen.sum(), outside.sum()
                n_un = to_cells(unseen.reshape(Hs, Ws).astype(np.int32), rot_k, per_cell)
                lab = (2 * n_un >= np.maximum(n_valid_cell, 1)).astype(np.int8)
                lab[n_valid_cell < cell_min_valid * per_cell * per_cell] = -1
                cells[ki, r, ti] = lab.reshape(-1)
    return {"pix": pix, "cells": cells}
