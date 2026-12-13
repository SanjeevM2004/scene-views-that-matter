"""The target ladder: one function scores ANY predictor at every level of detail (docs/evaluation_pipeline.md).

Truth points of a room = its labelled voxels (room.X: occupied first, then free) + its scanned mesh voxels
that no pool frame saw (room._extra_X, all occupied). A predictor gives, for all these points:
  occ   (N+M,) bool   predicted occupied
  sem   (N+M,) int    predicted class of occupied points (0 = other surface, 1..17 = CLASSES), or None
The geometric oracle O(k) "predicts" exactly what the k views saw (true class on seen surface).

  L1  room size            1 - mean relative error of the room box (L, W, H) from predicted occupied points
  L2  occupancy @ 1 m      Youden's J = TPR - FPR over the KNOWN cells (cells containing labelled points):
  L3  occupancy @ 50 cm      TPR = occupied cells predicted occupied, FPR = known-free cells predicted occupied.
  L4  occupancy @ 20 cm      Base-rate free: "everything occupied" scores 0, perfect 1, geometry = its coverage.
  L5  occupancy @ 10 cm      (A cell is occupied if any labelled point inside is occupied.)
  Obj objects found        at furniture scale (20 cm cells): share of objects with >= 70% of their surface cells
                           predicted AND <= 50% of the known-free cells within 30 cm of the box predicted occupied
  Known space only: predictions in unscanned space neither help nor hurt; no distance tolerance.
  L1 (room size) is reported but is NOT informative under this protocol (any predictor covering the observed
  region recovers its extent); it is excluded from the main figure.
  O2  classes present      F1 of the set of object classes in the room (class present if >= NMIN voxels)
  O3  counts per class     mean over classes of min(n_pred, n_true) / max(n_pred, n_true)
  O4  where (50 cm cells)  F1 of (class, 50 cm cell of the object centre), match within 1 cell
  O5  semantic occupancy   mean IoU over the room's object classes of per-voxel class predictions
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

CLASSES = ["cabinet", "refrigerator", "shelf", "stove", "bed", "sink", "washer", "toilet", "bathtub", "oven",
           "dishwasher", "fireplace", "stool", "chair", "table", "tv_monitor", "sofa"]
CLS = {c: i + 1 for i, c in enumerate(CLASSES)}       # 0 = other surface (walls, floor, unannotated objects)
N_SEM = len(CLASSES) + 1
CELLS = {"L2": 1.0, "L3": 0.5, "L4": 0.2, "L5": 0.1}
LEVELS = ["L1", "L2", "L3", "L4", "L5", "Obj", "O2", "O3", "O4", "O5"]
GEOMETRY_LEVELS = ["L1", "L2", "L3", "L4", "L5", "Obj"]
NMIN = 10                                             # voxels needed to call a class / an instance present
VOX = 0.1


def truth(room) -> dict:
    """Cached per room: all truth points, occupancy, class, PCA axes for the room box, true objects."""
    if getattr(room, "_ladder", None) is None:
        from utils.object_eval import object_boxes, room_objects, PAD
        room_objects(room)                                         # builds room._extra_X
        P = np.concatenate([room.X.cpu().numpy(), room._extra_X.cpu().numpy()])
        n_lab = len(room.X)
        occ = np.r_[room.y.cpu().numpy() > 0.5, np.ones(len(P) - n_lab, bool)]
        cls = np.zeros(len(P), int)
        best = np.full(len(P), np.inf)
        objects = []
        for b in object_boxes(room.pack):
            c, R, half = np.array(b["centroid"]), np.array(b["R"]), np.array(b["half"])
            inside = (np.abs((P - c) @ R) <= half + PAD).all(1) & occ
            vol = float(np.prod(half))
            take = inside & (vol < best)                           # smallest box wins on overlaps
            cls[take], best[take] = CLS.get(b["label"], 0), vol
            if inside.any() and b["label"] in CLS:
                objects.append((CLS[b["label"]], c))
        xy = P[occ, :2] - P[occ, :2].mean(0)
        _, _, Vt = np.linalg.svd(xy, full_matrices=False)          # room axes in the floor plane
        room._ladder = {"P": P, "occ": occ, "cls": cls, "axes": Vt, "objects": objects, "n_lab": n_lab}
    return room._ladder


def _extent(Q, axes):
    if len(Q) < 10:
        return None
    xy = Q[:, :2] @ axes.T
    pts = np.c_[xy, Q[:, 2]]
    lo, hi = np.percentile(pts, 1, axis=0), np.percentile(pts, 99, axis=0)
    return hi - lo


def _components(points_idx, P):
    """Connected components (26-neighbour) of voxels -> list of (size, centroid)."""
    if len(points_idx) == 0:
        return []
    ijk = np.floor(P[points_idx] / VOX).astype(int)
    ijk -= ijk.min(0)
    grid = np.zeros(ijk.max(0) + 1, bool)
    grid[tuple(ijk.T)] = True
    lab, n = ndimage.label(grid, structure=np.ones((3, 3, 3)))
    ids = lab[tuple(ijk.T)]
    out = []
    for j in range(1, n + 1):
        m = ids == j
        if m.sum() >= NMIN:
            out.append((int(m.sum()), P[points_idx[m]].mean(0)))
    return out


OFFSETS = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)])


def _cells(Q, s):
    return np.unique(np.floor(Q / s).astype(np.int64), axis=0)


def _near_slow(A, B):
    """Reference implementation (27 shifted look-ups); kept for testing _near."""
    if len(A) == 0 or len(B) == 0:
        return np.zeros(len(A), bool)
    lo = np.minimum(A.min(0), B.min(0)) - 2
    enc = lambda x: ((x[:, 0] - lo[0]) * 100_000 + (x[:, 1] - lo[1])) * 100_000 + (x[:, 2] - lo[2])
    bset = enc(B)
    return np.any([np.isin(enc(A + o), bset) for o in OFFSETS], axis=0)


def _near(A, B):
    """For each integer cell in A (n, 3): is any cell of B within one cell (Chebyshev)? Dense-grid dilation."""
    if len(A) == 0 or len(B) == 0:
        return np.zeros(len(A), bool)
    lo = np.minimum(A.min(0), B.min(0)) - 1
    hi = np.maximum(A.max(0), B.max(0)) + 1
    grid = np.zeros(hi - lo + 1, bool)
    grid[tuple((B - lo).T)] = True
    grid = ndimage.binary_dilation(grid, structure=np.ones((3, 3, 3), bool))
    return grid[tuple((A - lo).T)]


def _f1_tol(T, Pr):
    if len(T) == 0 and len(Pr) == 0:
        return 1.0
    rec, prec = _near(T, Pr).mean() if len(T) else 0.0, _near(Pr, T).mean() if len(Pr) else 0.0
    return 0.0 if rec + prec == 0 else float(2 * rec * prec / (rec + prec))


def ladder_scores(room, occ_pred: np.ndarray, sem_pred: np.ndarray | None, obj: dict | None = None,
                  pred_points: np.ndarray | None = None) -> dict:
    """occ_pred (N+M,) bool over the truth points, sem_pred (N+M,) int or None, obj = object_scores(...).
    pred_points (Q, 3): ALL predicted occupied voxel centres if the predictor also predicts outside the truth
    points (e.g. VGGT); default = the truth points it predicts occupied."""
    t = truth(room)
    P, occ, cls = t["P"], t["occ"], t["cls"]
    Q = P[occ_pred] if pred_points is None else pred_points
    out = {}
    # L1 room size
    te, pe = _extent(P[occ], t["axes"]), _extent(Q, t["axes"])
    out["L1"] = 0.0 if pe is None else float(np.clip(1 - np.mean(np.abs(pe - te) / te), 0, 1))
    # L2-L5: Youden's J over known cells
    for lev, s in CELLS.items():
        T, K, Pr = _enc(_cells(P[occ], s)), _enc(_cells(P, s)), _enc(_cells(Q, s))
        Fr = K[~np.isin(K, T)]                                   # known-free cells
        tpr = np.isin(T, Pr).mean() if len(T) else 0.0
        fpr = np.isin(Fr, Pr).mean() if len(Fr) else 0.0
        out[lev] = float(tpr - fpr)
    out["Obj"] = _objects_found_cells(room, t, Q)
    if sem_pred is None:
        out.update({k: np.nan for k in ("O2", "O3", "O4", "O5")})
        return out
    pc = np.where(occ_pred, sem_pred, -1)                          # -1 = empty
    tc = np.where(occ, cls, -1)
    true_classes = sorted({c for c, _ in t["objects"]})
    # O5 semantic occupancy: mean IoU over the room's object classes
    ious = [((pc == c) & (tc == c)).sum() / max(((pc == c) | (tc == c)).sum(), 1) for c in true_classes]
    out["O5"] = float(np.mean(ious)) if ious else np.nan
    # O2 classes present
    pred_classes = {c for c in range(1, N_SEM) if (pc == c).sum() >= NMIN}
    T = set(true_classes)
    out["O2"] = 1.0 if not T and not pred_classes else 2 * len(T & pred_classes) / (len(T) + len(pred_classes))
    # O3 counts and O4 locations from connected components of each predicted class
    true_cnt = {c: sum(1 for cc, _ in t["objects"] if cc == c) for c in T}
    comps = {c: _components(np.flatnonzero(pc == c), P) for c in T | pred_classes}
    ratios = []
    for c in T | pred_classes:
        n_p, n_t = len(comps[c]), true_cnt.get(c, 0)
        ratios.append(min(n_p, n_t) / max(n_p, n_t) if max(n_p, n_t) else 1.0)
    out["O3"] = float(np.mean(ratios)) if ratios else np.nan
    tp = n_pred = n_true = 0
    for c in T | pred_classes:
        tcells = [np.floor(cen / 0.5).astype(int) for cc, cen in t["objects"] if cc == c]
        pcells = [np.floor(cen / 0.5).astype(int) for _, cen in comps[c]]
        n_pred, n_true = n_pred + len(pcells), n_true + len(tcells)
        used = set()
        for pcell in pcells:
            for j, tcell in enumerate(tcells):
                if j not in used and np.abs(pcell - tcell).max() <= 1:
                    used.add(j)
                    tp += 1
                    break
    out["O4"] = 2 * tp / (n_pred + n_true) if n_pred + n_true else np.nan
    return out


def _enc(c):
    return (c[:, 0] * 2_000_003 + c[:, 1]) * 2_000_003 + c[:, 2] if len(c) else np.zeros(0, np.int64)


def _objects_found_cells(room, t, Q, s: float = 0.2) -> float:
    """Objects at 20 cm cells, known space only (see module docstring)."""
    from utils.object_eval import object_boxes, PAD, ZONE, ALPHA, PREC
    P, occ = t["P"], t["occ"]
    known = _enc(_cells(P, s))
    occ_cells = _enc(_cells(P[occ], s))
    qc = _cells(Q, s) if len(Q) else np.zeros((0, 3), np.int64)
    qe = _enc(qc)
    keep = np.isin(qe, known)
    qc, qe = qc[keep], qe[keep]
    found = []
    for b in object_boxes(room.pack):
        c, R, half = np.array(b["centroid"]), np.array(b["R"]), np.array(b["half"])
        surf = occ & (np.abs((P - c) @ R) <= half + PAD).all(1)
        if not surf.any():
            continue
        sc = _enc(_cells(P[surf], s))
        cover = np.isin(sc, qe).mean()
        kc = _cells(P[(np.abs((P - c) @ R) <= half + ZONE).all(1)], s)   # known cells around the object
        kfree = _enc(kc)[~np.isin(_enc(kc), occ_cells)]
        fpr = np.isin(kfree, qe).mean() if len(kfree) else 0.0
        found.append(cover >= ALPHA and fpr <= 1 - PREC)
    return float(np.mean(found)) if found else np.nan


def _objects_found_tol(room, t, Q) -> float:
    from utils.object_eval import object_boxes, PAD, ZONE, ALPHA, PREC
    P, occ = t["P"], t["occ"]
    qv = np.floor(Q / VOX).astype(np.int64)
    found = []
    for b in object_boxes(room.pack):
        c, R, half = np.array(b["centroid"]), np.array(b["R"]), np.array(b["half"])
        surf = occ & (np.abs((P - c) @ R) <= half + PAD).all(1)
        if not surf.any():
            continue
        sv = np.floor(P[surf] / VOX).astype(np.int64)
        cover = _near(sv, qv).mean() if len(qv) else 0.0
        zq = qv[(np.abs((Q - c) @ R) <= half + ZONE).all(1)] if len(Q) else qv
        tv = np.floor(P[occ] / VOX).astype(np.int64)
        prec = _near(zq, tv).mean() if len(zq) else 0.0
        found.append(cover >= ALPHA and prec >= PREC)
    return float(np.mean(found)) if found else np.nan


def oracle_inputs(room, seen_occ_lab: np.ndarray):
    """Geometric oracle: occupied = surface the k views saw (labelled occ voxels only; extra never seen);
    class = true class of that surface."""
    t = truth(room)
    occ_pred = np.zeros(len(t["P"]), bool)
    occ_pred[np.flatnonzero(seen_occ_lab)] = True                 # occ voxels come first in room.X
    return occ_pred, np.where(occ_pred, t["cls"], 0)
