#!/usr/bin/env python3
"""Predict with the paper-faithful baselines (models/faithful.py) and cache their occupied voxels, scored
exactly like VGGT-1B: the model gets ONLY the given k frames (tokens; no poses, no depth); its world points
(frame-1 frame, own cameras) are aligned to the room with one similarity transform fitted between its
predicted cameras and the true ones (eval/sota_vggt.sim3), the 20% least confident points are dropped, and
the rest are voxelised (10 cm). k = 1: VGGT is scale-free, so skipped; CUT3R / Point3R are metric, so a rigid
transform from the single camera is used (scale 1).
--poses true: the model's own camera-frame geometry (VGGT: depth; CUT3R / Point3R: self point map) placed
with the TRUE cameras (the input our model gets). CUT3R / Point3R are metric: scale 1. VGGT's depth is
scale-free and its own cameras are too poor to fix the scale, so it gets the ORACLE scale (mean distance of the
true frame-1 point map, from sensor depth: one number per frame set). That favours VGGT: an UPPER BOUND.

  python eval/sota_faithful.py --model vggt_faithful --mode random --rooms test   # fair_eval frames
  python eval/sota_faithful.py --model vggt_faithful --mode firstk --rooms test   # first k pool frames
Outputs: results/sota/<model>_random/<vid>.npz (keys k{k}_s{s}), results/sota/<model>_firstk/<vid>.npz (k{k})
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from eval.sota_vggt import sim3  # noqa: E402
from models.faithful import FAITHFUL  # noqa: E402
from utils.faithful import Rooms, predict_points  # noqa: E402
from utils.paths import CHECKPOINTS, PACKS, RESULTS  # noqa: E402
from utils.voxels import pack_keys  # noqa: E402

FIRSTK = (1, 2, 3, 5, 10, 20)


def align(pts, conf, Rp, Cp, R, C, metric: bool, conf_drop=0.2):
    if len(R) >= 2:
        Ra, s, t = sim3(Rp, Cp, R, C)
    elif metric:
        Ra, s = R[0] @ Rp[0].T, 1.0
        t = C[0] - Ra @ Cp[0]
    else:
        return None
    keep = conf >= np.quantile(conf, conf_drop)
    return s * pts[keep] @ Ra.T + t


def oracle_scale(pack: Path, rooms: Rooms, n: int, order) -> float:
    """VGGT's normalisation scale from the TRUE depth of the given frames (upper-bound variant only)."""
    from utils.faithful import collate, depth_small, ground_truth
    b = rooms.item(n, order)
    b["depth"] = torch.from_numpy(depth_small(pack)[order].astype(np.float32) / 1000).cuda()
    return float(ground_truth(collate([b]))["scale"][0])


def true_pose_points(o, R, C, s: float, conf_drop=0.2):
    cam, conf = o["cam"].reshape(len(R), -1, 3), o["cconf"].reshape(len(R), -1)
    keep = conf >= np.quantile(conf, conf_drop)
    w = s * np.einsum("kij,knj->kni", R, cam) + C[:, None]
    return w[keep]


def main() -> int:
    from fair_eval import given_frames, room_list
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=list(FAITHFUL), required=True)
    p.add_argument("--mode", choices=["random", "firstk"], default="random")
    p.add_argument("--rooms", default="test")
    p.add_argument("--ks", default="5,10,20")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--poses", choices=["own", "true"], default="own")
    a = p.parse_args()
    warnings.filterwarnings("ignore")
    model = FAITHFUL[a.model]().cuda().eval()
    model.load_state_dict(torch.load(CHECKPOINTS / a.model / "model.pt", map_location="cuda", weights_only=False)["model"])
    metric = a.model != "vggt_faithful"
    out = RESULTS / "sota" / (f"{a.model}_{a.mode}" + ("_truepose" if a.poses == "true" else ""))
    out.mkdir(parents=True, exist_ok=True)
    vids = room_list(a.rooms)
    rooms = Rooms([PACKS / v for v in vids], depth=False)
    if a.mode == "random":
        jobs = [(f"k{k}_s{s}", k, s) for k in map(int, a.ks.split(",")) for s in map(int, a.seeds.split(","))]
    else:
        jobs = [(f"k{k}", k, None) for k in FIRSTK]
    t0 = time.time()
    for n, vid in enumerate(vids):
        f = out / f"{vid}.npz"
        saved = dict(np.load(f)) if f.exists() else {}
        todo = [j for j in jobs if j[0] not in saved]
        if not todo:
            continue
        R, C, _ = rooms.cam[n]
        vox = float(np.load(PACKS / vid / "pack.npz")["voxel"])
        for key, k, s in todo:
            S = given_frames(vid, rooms.n_frames[n], k, s) if s is not None else np.arange(k)
            o = predict_points(model, rooms, n, S)
            Rt, Ct = R[o["order"]], C[o["order"]]
            if a.poses == "own":
                w = align(o["pts"], o["conf"], o["R"], o["C"], Rt, Ct, metric)
            else:
                s_ = 1.0 if metric else oracle_scale(PACKS / vid, rooms, n, o["order"])
                w = true_pose_points(o, Rt, Ct, s_)
            if w is not None:
                saved[key] = np.unique(pack_keys(np.floor(w / vox).astype(np.int64)))
        np.savez_compressed(f, **saved)
        print(f"  {a.model} {a.mode} {vid} ({n + 1}/{len(vids)}, {time.time() - t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
