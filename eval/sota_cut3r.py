#!/usr/bin/env python3
"""State of the art #2: CUT3R (Wang et al., CVPR 2025), zero-shot, scored on the full target ladder.

  1. eval/sota_cut3r_worker.py (separate process, CUT3R's own code) caches one streaming pass per test room
  2. this script: for each k, take the first k views' predicted points (causal: they depend only on views
     1..k), align CUT3R's frame to the room with one similarity transform fitted between its first k
     predicted cameras and the true camera poses (same protocol as VGGT; k = 1 has no scale reference),
     drop the 20% least confident points, voxelise (10 cm) and score with eval/ladder.py.
Test-time input to CUT3R: RGB frames only. Geometry levels only (CUT3R predicts no classes).

  python eval/sota_cut3r.py                 # runs the worker for missing rooms, then scores
Outputs: results/sota/cut3r/*.npz (cached predictions), results/performance/sota_cut3r/metrics.csv, summary.json
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.evaluate import curves  # noqa: E402
from eval.ladder import GEOMETRY_LEVELS, LEVELS, ladder_scores  # noqa: E402
from eval.sota_vggt import inplane, sim3  # noqa: E402
from utils.dataset import complete_packs, split_packs  # noqa: E402
from utils.metrics import fscore  # noqa: E402
from utils.object_eval import object_scores, room_objects  # noqa: E402
from utils.paths import PACKS, PROJECT_ROOT, RESULTS  # noqa: E402
from utils.room import Room  # noqa: E402
from utils.voxels import pack_keys, unpack_keys  # noqa: E402

CACHE = RESULTS / "sota" / "cut3r"
OUT = RESULTS / "performance" / "sota_cut3r"
KS = list(range(2, 31)) + list(range(35, 101, 5))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--conf_drop", type=float, default=0.2)
    p.add_argument("--tau", type=float, default=0.2)
    p.add_argument("--rooms", default=None, help="slice of test rooms for the worker, e.g. 0:5")
    p.add_argument("--worker_only", action="store_true")
    args = p.parse_args()
    _, test = split_packs(complete_packs(PACKS))
    sel = test
    if args.rooms:
        a, b = (int(v) if v else None for v in args.rooms.split(":"))
        sel = test[a:b]
    missing = [str(q) for q in sel if not (CACHE / f"{q.name}.npz").exists()]
    if missing:
        r = subprocess.run([sys.executable, str(PROJECT_ROOT / "eval" / "sota_cut3r_worker.py"), "--packs", *missing])
        if r.returncode != 0:
            print("worker failed", flush=True)
            return 1
    if args.worker_only or any(not (CACHE / f"{q.name}.npz").exists() for q in test):
        return 0
    rows, t0 = [], time.time()
    for i, pack in enumerate(test, 1):
        room = Room(pack, "cpu", None)
        z = np.load(CACHE / f"{pack.name}.npz")
        pts, conf, c2w, rot = z["pts"].astype(np.float32), z["conf"].astype(np.float32), z["c2w"], int(z["rot"])
        s_vox = float(np.load(pack / "pack.npz")["voxel"])
        room_objects(room)
        E = room._extra_X.numpy()
        keys_all = pack_keys(np.floor(room.X.numpy() / s_vox).astype(np.int64))
        keys_extra = pack_keys(np.floor(E / s_vox).astype(np.int64)) if len(E) else np.zeros(0, np.int64)
        occ = room.y.numpy() == 1
        X = room.X.numpy()
        Rr = inplane(rot)
        for k in [k for k in KS if k <= room.P]:
            Rt = room.R[:k].numpy() @ Rr.T
            Ra, s, t = sim3(c2w[:k, :3, :3], c2w[:k, :3, 3], Rt, room.C[:k].numpy())
            P_k, c_k = pts[:k].reshape(-1, 3), conf[:k].reshape(-1)
            keep = c_k >= np.quantile(c_k, args.conf_drop)
            w = s * P_k[keep] @ Ra.T + t
            pred_keys = np.unique(pack_keys(np.floor(w / s_vox).astype(np.int64)))
            P = np.isin(keys_all, pred_keys)
            Pe = np.isin(keys_extra, pred_keys)
            cs, _ = room.observed_counts(np.arange(k))
            row = {"video_id": pack.name, "k": k, "R_iou": (P & occ).sum() / max((P | occ).sum(), 1),
                   "R_fscore": fscore(X[P], room.occ, args.tau)}
            obj = object_scores(P, P.astype(float), room_objects(room), len(room.occ), cs > 0, Pe, Pe.astype(float))
            row |= {f"R_{m}": v for m, v in obj.items()}
            Qv = ((unpack_keys(pred_keys) + 0.5) * s_vox).astype(np.float32)
            row |= {f"R_lad_{lv}": v for lv, v in ladder_scores(room, np.r_[P, Pe], None, obj, Qv).items()}
            rows.append(row)
        print(f"  [{i}/{len(test)}] {pack.name}  ({time.time() - t0:.0f}s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "metrics.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    summary = {"model": "CUT3R (cut3r_512_dpt_4_64)", "test_inputs": "RGB frames only; true poses used only to align",
               "levels_not_available": [lv for lv in LEVELS if lv not in GEOMETRY_LEVELS], "at_k": {}}
    for k in (2, 5, 10, 20, 50, 100):
        ks, _, _ = curves(rows, "R_iou")
        if k in ks:
            summary["at_k"][k] = {f"lad_{lv}": round(float(curves(rows, f"R_lad_{lv}")[1][ks == k][0]), 4)
                                  for lv in GEOMETRY_LEVELS}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["at_k"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
