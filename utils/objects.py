"""Object-level visibility: an object is visible if >= thr of its voxels are seen (default 35%)."""
from __future__ import annotations

import numpy as np

OBJ_THR = 0.35


def box_voxels(centres: np.ndarray, box: dict) -> np.ndarray:
    """Indices of the voxel centres inside an oriented box (local = (p - m) A^T, |local| <= L/2)."""
    return np.nonzero((np.abs((centres - box["m"]) @ box["A"].T) <= box["L"] / 2).all(1))[0]


def object_stats(centres, s, boxes, thr=OBJ_THR):
    """Per object: its voxels (centre inside the box), fraction seen by this frame, and a status.

    s is the dict returned by utils.geometry.visibility for one frame."""
    out = []
    for b in boxes:
        idx = box_voxels(centres, b)
        if len(idx) == 0:
            continue
        frac = s["seen"][idx].mean()
        in_view = s["inside"][idx].any()
        status = "visible" if frac >= thr else "not visible"
        out.append(dict(b, idx=idx, frac=frac, n=len(idx), status=status, in_view=in_view))
    names = [o["label"] for o in out]                      # number repeated labels: cabinet 1, cabinet 2, ...
    for o in out:
        if names.count(o["label"]) > 1:
            o["name"] = f"{o['label']} {sum(1 for q in out[:out.index(o) + 1] if q['label'] == o['label'])}"
        else:
            o["name"] = o["label"]
    return out


def coverage_over_views(M: np.ndarray, order, objs, thr=OBJ_THR) -> dict:
    """As views in `order` are added: share of objects visible, seen at all, and share of voxels seen.

    M is a dense boolean frames x voxels matrix; objs come from object_stats."""
    cur = {"objects": [], "any": [], "voxels": []}
    u = np.zeros(M.shape[1], bool)
    for j in order:
        u |= M[j]
        fr = np.array([u[o["idx"]].mean() for o in objs])
        cur["objects"].append((fr >= thr).mean()); cur["any"].append((fr > 0).mean()); cur["voxels"].append(u.mean())
    return {key: np.array(v) for key, v in cur.items()}
