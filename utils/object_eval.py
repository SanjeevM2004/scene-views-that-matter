"""Object-level EVALUATION: annotated 3D objects (ARKitScenes 3DOD boxes) scored per predictor.
(utils/objects.py is the separate per-frame visibility helper used by analysis/.)

  object_boxes(pack)      -> list of {label, centroid (3,), R (3, 3) box axes as columns, half (3,)}
                             cached in <pack>/objects.json (extracted once from the raw annotation file)
  room_objects(room)      -> list of {label, surf: indices of the object's occupied voxels (in room.X),
                                      zone: indices of all labelled voxels within ZONE m of the box}
  object_scores(pred, prob, objs, n_occ, seen_occ) -> per-room object metrics for one predictor

Object rule (same for every predictor; the counting oracle "predicts" exactly the surfaces it saw):
  surface = the object's scanned mesh voxels: the labelled ones (seen by the 100-view pool) + the few the
            pool never saw (utils: unseen_mesh_voxels). Geometry can never count the latter; a model can.
  found   = >= ALPHA (70%) of the object's surface voxels predicted occupied
            AND >= PREC of the predicted-occupied voxels within ZONE m of the box are real surface
            (the precision guard: predicting "occupied" everywhere finds nothing)
  visible = >= ALPHA of the object's surface was seen by the k views (true depth); else hidden
  auc     = threshold-free: P(a surface voxel of the object scores above an empty voxel next to it)
            0.5 = no idea where the object is, 1 = perfect
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from utils.paths import RAW_3DOD

ALPHA, PREC, ZONE, PAD = 0.7, 0.5, 0.3, 0.05   # surface share, local precision, zone margin (m), box padding (m)


def unseen_mesh_voxels(pack: Path) -> np.ndarray:
    """(M, 3) centres of scanned mesh voxels that NO pool frame saw (true surface, not in the labels).
    Cached as <pack>/mesh_unseen_vox.npy (computed once from the raw mesh)."""
    cache = pack / "mesh_unseen_vox.npy"
    if not cache.exists():
        from utils.arkit import read_ply_vertices
        from utils.voxels import pack_keys, unpack_keys
        vid = pack.name
        hits = glob.glob(str(RAW_3DOD / "*" / vid / f"{vid}_3dod_mesh.ply"))
        if not hits:
            raise FileNotFoundError(f"no mesh_unseen_vox.npy in {pack} and no raw mesh for {vid}")
        z = np.load(pack / "pack.npz")
        s = float(z["voxel"])
        mesh = np.unique(pack_keys(np.floor(read_ply_vertices(Path(hits[0])) / s).astype(np.int64)))
        occ = pack_keys(np.floor(z["occ"] / s).astype(np.int64))
        np.save(cache, ((unpack_keys(mesh[~np.isin(mesh, occ)]) + 0.5) * s).astype(np.float32))
    return np.load(cache)


def object_boxes(pack: Path) -> list[dict]:
    cache = pack / "objects.json"
    if not cache.exists():
        vid = pack.name
        hits = glob.glob(str(RAW_3DOD / "*" / vid / f"{vid}_3dod_annotation.json"))
        if not hits:
            raise FileNotFoundError(f"no objects.json in {pack} and no raw annotation for {vid}")
        boxes = []
        for o in json.load(open(hits[0]))["data"]:
            b = o["segments"]["obbAligned"]
            boxes.append({"label": o["label"], "centroid": b["centroid"],
                          "R": np.array(b["normalizedAxes"]).reshape(3, 3).T.tolist(),   # columns = box axes
                          "half": (np.array(b["axesLengths"]) / 2).tolist()})
        cache.write_text(json.dumps(boxes, indent=1))
    return json.loads(cache.read_text())


def room_objects(room) -> list[dict]:
    """Objects of the room: surf = its labelled (pool-seen) surface voxels in room.X, extra = its scanned
    surface voxels no pool frame saw (indices into room._extra_X), zone = labelled voxels within ZONE m."""
    if getattr(room, "_objects", None) is None:
        X = room.X.cpu().numpy()
        E = unseen_mesh_voxels(room.pack)
        n_occ = len(room.occ)
        objs, extra_idx = [], []
        for b in object_boxes(room.pack):
            c, R, half = np.array(b["centroid"]), np.array(b["R"]), np.array(b["half"])
            q = np.abs((X - c) @ R)
            surf = np.flatnonzero((q <= half + PAD).all(1)[:n_occ])
            extra = np.flatnonzero((np.abs((E - c) @ R) <= half + PAD).all(1)) if len(E) else np.zeros(0, int)
            if len(surf) + len(extra):
                objs.append({"label": b["label"], "surf": surf, "extra": extra,
                             "zone": np.flatnonzero((q <= half + ZONE).all(1))})
                extra_idx.append(extra)
        used = np.unique(np.concatenate(extra_idx)) if extra_idx else np.zeros(0, int)
        remap = {int(e): i for i, e in enumerate(used)}
        for o in objs:
            o["extra"] = np.array([remap[int(e)] for e in o["extra"]], dtype=int)
        room._extra_X = room.X.new_tensor(E[used]) if len(used) else room.X.new_zeros((0, 3))
        room._objects = objs
    return room._objects


def object_scores(pred: np.ndarray, prob: np.ndarray, objs: list[dict], n_occ: int, seen_occ: np.ndarray,
                  pred_extra: np.ndarray, prob_extra: np.ndarray) -> dict:
    """pred/prob over room.X (occ first); pred_extra/prob_extra over room._extra_X (never seen by the pool);
    seen_occ (n_occ,) = labelled surface seen by the k views -> room-level means.
    An object's surface = labelled surface + unseen scanned surface; ALPHA = 70% of it."""
    found, vis, auc = [], [], []
    for o in objs:
        s, e, z = o["surf"], o["extra"], o["zone"]
        total = len(s) + len(e)
        pos, neg = z[z < n_occ], z[z >= n_occ]
        tp, fp = pred[pos].sum(), pred[neg].sum()
        prec = tp / (tp + fp) if tp + fp else 0.0
        found.append((pred[s].sum() + pred_extra[e].sum()) / total >= ALPHA and prec >= PREC)
        vis.append(seen_occ[s].sum() / total >= ALPHA)
        if len(neg):
            ps = np.r_[prob[s], prob_extra[e]]
            r = rankdata(np.r_[ps, prob[neg]])[: len(ps)]
            auc.append((r.sum() - len(ps) * (len(ps) + 1) / 2) / (len(ps) * len(neg)))
    found, vis = np.array(found), np.array(vis)
    return {"obj_found": found.mean() if len(found) else np.nan,
            "obj_visible": found[vis].mean() if vis.any() else np.nan,
            "obj_hidden": found[~vis].mean() if (~vis).any() else np.nan,
            "obj_auc": float(np.mean(auc)) if auc else np.nan}
