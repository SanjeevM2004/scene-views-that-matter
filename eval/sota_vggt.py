#!/usr/bin/env python3
"""State of the art for few views -> 3D: VGGT (Wang et al., CVPR 2025), scored with the SAME object rule.

What VGGT uses at test time:  ONLY the k RGB frames (no poses, no intrinsics, no depth, no training on our
rooms). It predicts, in one forward pass, per-pixel depth (+ confidence) and the k cameras, in its own frame
and scale. To compare in the room's coordinates we align its cameras to the true camera poses with one
similarity transform (rotation, translation, scale) per (room, k): the same pose information our models get.
k = 1 has no scale reference (one camera), so it is skipped.

Occupancy: every pixel's 3D point (confidence above the lowest 20% of the frame set) -> 10 cm voxel ->
"occupied". Then the same metrics as eval/evaluate.py (objects found with the 70% rule + local precision
guard, visible / hidden, voxel IoU / AP-like scores are not defined for a hard 0/1 prediction except IoU).

Outputs (VGGT never needs to run again):
  results/sota/vggt/<video_id>.npz       occupied voxel keys per k (the raw prediction, cached)
  results/performance/sota_vggt/metrics.csv, summary.json   per room, per k (same columns as evaluate.py: R_*)

  python eval/sota_vggt.py --ks 2,3,5,10,15,20 --width 518
Needs: pip install git+https://github.com/facebookresearch/vggt.git  (weights: facebook/VGGT-1B, ~5 GB)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import os

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.evaluate import curves  # noqa: E402
from utils.dataset import complete_packs, split_packs  # noqa: E402
from utils.features import load_pool_images  # noqa: E402
from utils.metrics import fscore  # noqa: E402
from utils.object_eval import object_scores, room_objects  # noqa: E402
from eval.ladder import GEOMETRY_LEVELS, LEVELS, ladder_scores  # noqa: E402
from utils.paths import CHECKPOINTS, PACKS, RESULTS  # noqa: E402

os.environ.setdefault("HF_HOME", str(CHECKPOINTS / "hf"))   # pretrained weights live in checkpoints/hf
from utils.room import Room  # noqa: E402
from utils.voxels import pack_keys  # noqa: E402
from utils.gpu import free_gpu, limit_gpu, safe_call  # noqa: E402

CACHE = RESULTS / "sota" / "vggt"


def load_vggt():
    """VGGT-1B with the big aggregator in bf16 and the heads in float32 (they run with autocast off): fits 8 GB."""
    from vggt.models.vggt import VGGT
    m = VGGT.from_pretrained("facebook/VGGT-1B").eval()
    m.aggregator.to(torch.bfloat16)
    return m.cuda()


def inplane(k: int) -> np.ndarray:
    """Camera axes of the image after np.rot90(img, k): d_rot = M^k d (x right, y down, z forward)."""
    M = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], float)
    return np.linalg.matrix_power(M, k % 4)


def sim3(R_pred, C_pred, R_true, C_true):
    """Similarity world_true <- world_pred from k >= 2 cameras: rotation = chordal mean of R_true R_pred^T,
    scale = ratio of camera spreads, translation = centroid match."""
    U, _, Vt = np.linalg.svd(sum(Rt @ Rp.T for Rt, Rp in zip(R_true, R_pred)))
    Ra = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    mp, mt = C_pred.mean(0), C_true.mean(0)
    sp = np.linalg.norm((C_pred - mp) @ Ra.T, axis=1).sum()
    s = np.linalg.norm(C_true - mt, axis=1).sum() / max(sp, 1e-9)
    return Ra, s, mt - s * Ra @ mp


@torch.no_grad()
def vggt_points(model, imgs: np.ndarray, width: int):
    """imgs (k, H, W, 3) uint8 upright -> world points (k, h, w, 3), conf (k, h, w), c2w R (k,3,3), C (k,3)
    in VGGT's own frame."""
    from vggt.utils.geometry import unproject_depth_map_to_point_map
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    x = torch.from_numpy(np.ascontiguousarray(imgs)).permute(0, 3, 1, 2).float().cuda() / 255
    H, W = x.shape[-2:]
    if W >= H:                                     # landscape: width = 518 (VGGT's training size)
        h, w = int(round(width * H / W / 14)) * 14, width
    else:                                          # portrait (upright 'Left'/'Right' rooms): longest side = 518
        h, w = width, int(round(width * W / H / 14)) * 14
    x = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
    with torch.autocast("cuda", dtype=torch.bfloat16):                            # weights are bf16 too (8 GB GPU)
        pred = model(x[None])
    ext, intr = pose_encoding_to_extri_intri(pred["pose_enc"], x.shape[-2:])          # cam_from_world (1,k,3,4)
    depth = pred["depth"][0].float().cpu().numpy()                                  # (k, h, w, 1)
    pts = unproject_depth_map_to_point_map(depth, ext[0].float().cpu().numpy(), intr[0].float().cpu().numpy())
    E = ext[0].float().cpu().numpy()
    R_c2w = np.transpose(E[:, :, :3], (0, 2, 1))
    C = -np.einsum("kij,kj->ki", R_c2w, E[:, :, 3])
    return pts, pred["depth_conf"][0].float().cpu().numpy(), R_c2w, C


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ks", default="2,3,4,5,6,8,10,12,15,20", help="k <= 20 keeps peak VRAM ~5.5 GB at width 518")
    p.add_argument("--width", type=int, default=518, help="VGGT input longest side (518 = its training size)")
    p.add_argument("--conf_drop", type=float, default=0.2, help="drop the least confident share of points")
    p.add_argument("--tau", type=float, default=0.2)
    p.add_argument("--rooms", default=None, help="slice of test rooms, e.g. 0:5 (for short restartable runs)")
    p.add_argument("--no_summary", action="store_true", help="only fill the prediction cache")
    p.add_argument("--sem_from", default=None, help="add classes from this run's semantic probe on the frozen "
                   "model's features (e.g. dinov2): 'VGGT geometry + shared semantic reader' for O2-O5")
    args = p.parse_args()
    OUT = RESULTS / "performance" / (f"sota_vggt_w{args.width}" + (f"_sem_{args.sem_from}" if args.sem_from else ""))
    sem_model = sem_probe = None
    if args.sem_from:
        from eval.probe import OccupancyProbe, probe_logits
        from eval.ladder import N_SEM
        from models import get_model
        sem_model = get_model(args.sem_from).cuda().eval()
        sem_probe = OccupancyProbe(sem_model.out_dim + getattr(sem_model, "query_dim", 0), n_out=N_SEM).cuda()
        sem_probe.load_state_dict(torch.load(RESULTS / "performance" / args.sem_from / "probe_S.pt"))
        sem_probe.eval()
    ks = [int(k) for k in args.ks.split(",")]
    limit_gpu(0.85)
    CACHE.mkdir(parents=True, exist_ok=True)

    model = None
    _, test = split_packs(complete_packs(PACKS))
    if args.rooms:
        a, b = (int(v) if v else None for v in args.rooms.split(":"))
        test = test[a:b]
    rows, t0 = [], time.time()
    for i, pack in enumerate(test, 1):
        room = Room(pack, "cuda", sem_model.token_cache if sem_model is not None else None)
        s_vox = float(np.load(pack / "pack.npz")["voxel"])
        imgs, rot = load_pool_images(pack)                                          # upright, as VGGT expects
        Rr = inplane(rot)
        cache = CACHE / f"{pack.name}_w{args.width}.npz"
        saved = dict(np.load(cache)) if cache.exists() else {}
        keys_all = pack_keys(np.floor(room.X.cpu().numpy() / s_vox).astype(np.int64))
        room_objects(room)                                                          # builds room._extra_X
        E = room._extra_X.cpu().numpy()
        keys_extra = pack_keys(np.floor(E / s_vox).astype(np.int64)) if len(E) else np.zeros(0, np.int64)
        y = room.y.cpu().numpy()
        occ = y == 1
        X = room.X.cpu().numpy()
        for k in ks:
            if f"k{k}" not in saved:
                if model is None:
                    model = load_vggt()
                out = safe_call(vggt_points, model, imgs[:k], args.width)
                if out is None:                                                    # recorded as missing, no crash
                    continue
                pts, conf, Rp, Cp = out
                Rt = room.R[:k].cpu().numpy() @ Rr.T                                   # true c2w of the upright images
                Ra, s, t = sim3(Rp, Cp, Rt, room.C[:k].cpu().numpy())
                keep = conf >= np.quantile(conf, args.conf_drop)
                w = s * pts[keep] @ Ra.T + t
                saved[f"k{k}"] = np.unique(pack_keys(np.floor(w / s_vox).astype(np.int64)))
                np.savez_compressed(cache, **saved)
                del pts, conf, out
                free_gpu()
            if f"k{k}" not in saved:
                continue
            pred_keys = saved[f"k{k}"]
            P = np.isin(keys_all, pred_keys)
            Pe = np.isin(keys_extra, pred_keys)
            cs, _ = room.observed_counts(np.arange(k))
            row = {"video_id": pack.name, "k": k,
                   "R_iou": (P & occ).sum() / max((P | occ).sum(), 1),
                   "R_fscore": fscore(X[P], room.occ, args.tau)}
            obj = object_scores(P, P.astype(float), room_objects(room), len(room.occ), cs > 0, Pe, Pe.astype(float))
            row |= {f"R_{m}": v for m, v in obj.items()}
            from utils.voxels import unpack_keys
            Qv = ((unpack_keys(pred_keys) + 0.5) * s_vox).astype(np.float32)                  # all VGGT voxels
            sem = None
            if sem_model is not None:                                          # shared semantic reader
                with torch.no_grad():
                    vw = room.views(np.arange(k))
                    Xall = torch.cat([room.X, room._extra_X]) if len(room._extra_X) else room.X
                    sem = probe_logits(sem_probe, sem_model(vw), vw, Xall).argmax(-1).cpu().numpy()
            row |= {f"R_lad_{lv}": v for lv, v in ladder_scores(room, np.r_[P, Pe], sem, obj, Qv).items()}
            rows.append(row)
        print(f"  [{i}/{len(test)}] {pack.name}  ({time.time() - t0:.0f}s)", flush=True)
    if args.no_summary:
        return 0
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "metrics.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    summary = {"model": "VGGT-1B", "input_width": args.width, "test_inputs": "RGB frames only; true poses used only to align its output",
               "width": args.width, "at_k": {}}
    for k in ks:
        summary["at_k"][k] = {m: round(float(curves(rows, f"R_{m}")[1][curves(rows, f"R_{m}")[0] == k][0]), 4)
                              for m in ["iou", "fscore", "obj_found", "obj_visible", "obj_hidden"]
                              + [f"lad_{lv}" for lv in GEOMETRY_LEVELS]}
    summary["levels_not_available"] = [lv for lv in LEVELS if lv not in GEOMETRY_LEVELS]
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["at_k"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
