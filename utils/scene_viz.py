"""Helpers for qualitative scene plots: frames, projection, object boxes, per-voxel predictions.

All image coordinates are in sensor orientation (as stored in the pack); show_frame rotates the image
upright with the video's sky_direction and maps projected points the same way.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from utils.arkit import ROT_K
from utils.depth import BINS
from utils.object_eval import ALPHA, PAD, PREC, object_boxes, room_objects, unseen_mesh_voxels

BOX_EDGES = [(0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3), (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7)]


def frame_time(name) -> float:
    """'48018962_6790.132.png' -> 6790.132 (seconds in the video)."""
    return float(str(name).rsplit("_", 1)[1][:-4])


def upright_k(room) -> int:
    return ROT_K.get(room.meta.get("sky_direction", "Up"), 0)


def rgb(room, i: int) -> np.ndarray:
    return np.asarray(Image.open(room.pack / "rgb" / str(room.names[i])))


def expected_depth(prob: np.ndarray) -> np.ndarray:
    """(..., 32, Gh, Gw) depth-bin probabilities -> (..., Gh, Gw) metres (mean in log depth)."""
    return np.exp((prob * np.log(BINS)[:, None, None]).sum(-3))


def project(room, i: int, X: np.ndarray):
    """World points (N, 3) -> pixel coords (N, 2) in frame i (sensor orientation), camera depth z (N,)."""
    R, C = room.R[i].cpu().numpy(), room.C[i].cpu().numpy()
    fx, fy, cx, cy = room.intr[i].cpu().numpy()
    q = (X - C) @ R
    z = q[:, 2]
    zs = np.maximum(z, 1e-3)
    return np.stack([fx * q[:, 0] / zs + cx, fy * q[:, 1] / zs + cy], 1), z


def rot_uv(uv: np.ndarray, W: int, H: int, k: int) -> np.ndarray:
    """Pixel coords in an (H, W) image -> coords after np.rot90(image, k)."""
    u, v = uv[:, 0], uv[:, 1]
    for _ in range(k % 4):
        u, v, W, H = v, W - 1 - u, H, W
    return np.stack([u, v], 1)


def show_frame(ax, room, i: int):
    """Draw frame i upright on ax; return to_img(X) -> (uv_upright (M, 2), mask of X in front of the camera)."""
    im = rgb(room, i)
    H, W = im.shape[:2]
    k = upright_k(room)
    up = np.rot90(im, k)
    ax.imshow(up)
    ax.set_xlim(-0.5, up.shape[1] - 0.5)
    ax.set_ylim(up.shape[0] - 0.5, -0.5)
    ax.set_xticks([]); ax.set_yticks([])

    def to_img(X):
        uv, z = project(room, i, X)
        return rot_uv(uv, W, H, k), z > 0.1
    return to_img


def draw_box(ax, to_img, box: dict, **kw):
    """3D box edges projected with to_img (edges with an end behind the camera are skipped)."""
    uv, front = to_img(box_corners(box))
    for a, b in BOX_EDGES:
        if front[a] and front[b]:
            ax.plot(uv[[a, b], 0], uv[[a, b], 1], **kw)


def box_corners(b: dict) -> np.ndarray:
    c, R, h = np.array(b["centroid"]), np.array(b["R"]), np.array(b["half"])
    s = np.array([[i, j, l] for i in (-1, 1) for j in (-1, 1) for l in (-1, 1)], float)
    return c + (s * h) @ R.T


def object_boxes_aligned(room) -> list[dict]:
    """The annotation boxes in the same order as utils.object_eval.room_objects (which drops boxes with no
    surface voxels), using the same test."""
    X = room.X.cpu().numpy()[: len(room.occ)]
    E = unseen_mesh_voxels(room.pack)
    out = []
    for b in object_boxes(room.pack):
        c, R, h = np.array(b["centroid"]), np.array(b["R"]), np.array(b["half"])
        inside = (np.abs((X - c) @ R) <= h + PAD).all(1).any()
        inside_e = len(E) and (np.abs((E - c) @ R) <= h + PAD).all(1).any()
        if inside or inside_e:
            out.append(b)
    return out


def frame_sees(room, i: int, which: str = "occ") -> np.ndarray:
    """Indices of occ (or free) voxels that frame i observes (true depth, occlusion-aware)."""
    ptr, idx = room.occ_vis if which == "occ" else room.free_vis
    return idx[ptr[i]:ptr[i + 1]]


def far_frames(room, S, min_dt: float = 2.0) -> np.ndarray:
    """Pool frames not in S that are at least min_dt seconds away from every frame in S."""
    t = np.array([frame_time(n) for n in room.names])
    ts = t[np.asarray(S)]
    ok = np.abs(t[:, None] - ts[None]).min(1) >= min_dt
    ok[np.asarray(S)] = False
    return np.flatnonzero(ok)


def dt_to_given(room, f: int, S) -> float:
    t = np.array([frame_time(n) for n in room.names])
    return float(np.abs(t[f] - t[np.asarray(S)]).min())


@torch.no_grad()
def predict(room, model, probe, S, rep=None) -> dict:
    """Probe answers for the k views S. P/p over room.X (occ first, then free), PE/pe over room._extra_X
    (scanned surface no pool frame saw), seen = occ voxels a given view saw (true depth). model=None for the
    position-only probe."""
    from eval.probe import probe_logits
    views = room.views(np.asarray(S))
    if rep is None and model is not None:
        rep = model(views)
    objs = room_objects(room)
    t = probe.threshold.item()
    p = torch.sigmoid(probe_logits(probe, rep, views, room.X)).cpu().numpy()
    pe = torch.sigmoid(probe_logits(probe, rep, views, room._extra_X)).cpu().numpy() if len(room._extra_X) \
        else np.zeros(0)
    cs, cf = room.observed_counts(np.asarray(S))
    return dict(rep=rep, p=p, P=p > t, pe=pe, PE=pe > t, seen=cs > 0, seen_free=cf > 0, objs=objs, thr=t)


def object_rows(room, res: dict) -> list[dict]:
    """Per object: share of its surface seen by the given views (vis), share predicted (cov), local
    precision (prec) and found (the eval rule: cov >= 70% and prec >= 50%)."""
    n_occ = len(room.occ)
    P, PE, seen = res["P"], res["PE"], res["seen"]
    rows = []
    for o in res["objs"]:
        s, e, z = o["surf"], o["extra"], o["zone"]
        total = len(s) + len(e)
        pos, neg = z[z < n_occ], z[z >= n_occ]
        tp, fp = P[pos].sum(), P[neg].sum()
        prec = tp / (tp + fp) if tp + fp else 0.0
        cov = (P[s].sum() + PE[e].sum()) / total
        rows.append(dict(label=o["label"], vis=seen[s].sum() / total, cov=cov, prec=prec,
                         found=bool(cov >= ALPHA and prec >= PREC), surf=s, extra=e))
    return rows
