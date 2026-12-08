"""ARKitScenes 3DOD -> per-scan manifest of 32 spread-out views (CPU only).

Expected layout (from apple/ARKitScenes `download_data.py 3dod`):
  <root>/<Training|Validation>/<video_id>/
      <video_id>_frames/lowres_wide/<video_id>_<ts>.png
      <video_id>_frames/lowres_wide_intrinsics/<video_id>_<ts>.pincam
      <video_id>_frames/lowres_wide.traj
      <video_id>_3dod_annotation.json
This layout is from the ARKitScenes docs and has NOT been verified on our copy
yet. Run --inspect first; it fails loudly and prints what it finds.

Steps per scan
  1. read trajectory (world->camera angle-axis + translation; inverted to c2w)
  2. match PNG frames to trajectory timestamps
  3. align world so gravity is +z (up axis from data or --up-axis)
  4. farthest-point sample 32 views on (position, viewing direction)
  5. per-scan upright rotation k (np.rot90), applied to stored poses
  6. object labels (17 classes) and per-view class visibility (frustum test,
     no occlusion handling)

  python scripts/prep_arkitscenes.py --root $DATA/3dod --inspect 20
  python scripts/prep_arkitscenes.py --root $DATA/3dod --out data/arkit_manifest.jsonl --workers 32
"""
import argparse
import csv
import json
import sys
from collections import Counter
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mvfp import CLASSES  # noqa: E402
from mvfp.poses import rotate_camera, upright_k  # noqa: E402

GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])
AXES = {"x": 0, "y": 1, "z": 2}


# ------------------------------------------------------------------ reading
def find_scans(root: Path):
    """Scans laid out as <root>/<Training|Validation>/<id>/<id>_frames/lowres_wide.traj.

    Looks only at that layout (a recursive glob over ~3M files on NFS is very slow).
    """
    scans = []
    for fold in ("Training", "Validation"):
        fdir = root / fold
        if not fdir.is_dir():
            continue
        for scan_dir in sorted(fdir.iterdir()):
            if (scan_dir / f"{scan_dir.name}_frames" / "lowres_wide.traj").is_file():
                scans.append((scan_dir.name, fold, scan_dir))
    return scans


def read_traj(path: Path):
    ts, poses = [], []
    for line in path.read_text().strip().splitlines():
        tok = line.split()
        if len(tok) < 7:
            continue
        w2c = np.eye(4)
        w2c[:3, :3] = Rotation.from_rotvec([float(t) for t in tok[1:4]]).as_matrix()
        w2c[:3, 3] = [float(t) for t in tok[4:7]]
        ts.append(float(tok[0]))
        poses.append(np.linalg.inv(w2c))
    return np.array(ts), np.array(poses)


def frame_ts(png: Path, video_id: str) -> float:
    return float(png.stem[len(video_id) + 1:])


def read_pincam(path: Path):
    w, h, fx, fy, cx, cy = [float(x) for x in path.read_text().split()[:6]]
    return int(w), int(h), fx, fy, cx, cy


def read_boxes(path: Path, scale: float = 1.0):
    """-> list of (label, centroid[3], corners[8,3]) in metres.

    Use `obbAligned`: metres, in the same z-up world frame as lowres_wide.traj.
    The sibling `obb` field is in centimetres in a y-up annotation frame; reading it
    (as this script did until 2026-12) puts boxes away from the cameras and makes the
    per-view visibility labels wrong (labels and counts are unaffected).
    """
    data = json.loads(path.read_text())
    boxes = []
    for obj in data.get("data", []):
        label = obj.get("label", "").strip().lower().replace(" ", "_")
        obb = obj.get("segments", {}).get("obbAligned")
        if obb is None:
            continue
        c = np.array(obb["centroid"], dtype=np.float64) * scale
        ext = np.array(obb["axesLengths"], dtype=np.float64) * scale / 2
        R = np.array(obb["normalizedAxes"], dtype=np.float64).reshape(3, 3).T
        signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
        corners = c + (signs * ext) @ R.T
        boxes.append((label, c, corners))
    return boxes


def read_metadata(path):
    if not path:
        return {}
    out = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            row = {k.strip().lower(): (v or "").strip() for k, v in row.items()}
            vid = _norm_id(row.get("video_id"))
            row["visit_id"] = _norm_id(row.get("visit_id"))     # "" when NA/missing
            out[vid] = row
    return out


def _norm_id(x) -> str:
    """'40753679', '40753679.0' -> '40753679'; 'NA', 'nan', '' -> ''."""
    x = (x or "").strip()
    if x.lower() in ("", "na", "nan", "none"):
        return ""
    try:
        return str(int(float(x)))
    except ValueError:
        return x


# ------------------------------------------------------------------ geometry
def detect_up(poses_c2w, box_centroids):
    """Up axis = world axis least aligned with camera forward directions
    (phones are held roughly level). Sign: furniture centroids sit below the
    camera on average. Returns (axis_char, sign, confidence)."""
    fwd = poses_c2w[:, :3, 2]
    align = np.abs(fwd).mean(0)                       # per world axis
    axis = int(np.argmin(align))
    conf = float(np.sort(align)[1] - align[axis])
    if len(box_centroids):
        sign = 1.0 if np.mean(box_centroids[:, axis]) < np.mean(poses_c2w[:, axis, 3]) else -1.0
    else:
        sign = 1.0
    return "xyz"[axis], sign, conf


def align_up(axis: str, sign: float) -> np.ndarray:
    """Proper rotation taking world `sign*axis` to +z."""
    a = AXES[axis]
    up = np.zeros(3)
    up[a] = sign
    target = np.array([0.0, 0.0, 1.0])
    if np.allclose(up, target):
        return np.eye(3)
    if np.allclose(up, -target):
        return np.diag([1.0, -1.0, -1.0])
    v = np.cross(up, target)
    angle = np.arccos(np.clip(up @ target, -1, 1))
    return Rotation.from_rotvec(v / np.linalg.norm(v) * angle).as_matrix()


def farthest_point(poses, n, alpha=1.0):
    pos, fwd = poses[:, :3, 3], poses[:, :3, 2]
    chosen = [0]
    d = np.full(len(poses), np.inf)
    for _ in range(n - 1):
        last = chosen[-1]
        dl = np.linalg.norm(pos - pos[last], axis=1) + alpha * (1 - fwd @ fwd[last])
        d = np.minimum(d, dl)
        d[chosen] = -1
        chosen.append(int(np.argmax(d)))
    return chosen


def visible(corners_all, T_c2w, intr, max_depth=8.0):
    """corners_all [M,9,3] (centroid + 8 corners) -> [M] bool, frustum test."""
    w, h, fx, fy, cx, cy = intr
    R, t = T_c2w[:3, :3], T_c2w[:3, 3]
    pc = (corners_all - t) @ R                        # world -> camera
    z = pc[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = fx * pc[..., 0] / z + cx
        v = fy * pc[..., 1] / z + cy
    ok = (z > 0.1) & (z < max_depth) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return ok.any(axis=1)


# ------------------------------------------------------------------ per scan
def process_scan(item, args, meta):
    video_id, fold, scan_dir = item
    try:
        fdir = scan_dir / f"{video_id}_frames"
        ts, poses = read_traj(fdir / "lowres_wide.traj")
        if args.camera_convention == "opengl":
            poses = poses @ GL_TO_CV
        pngs = sorted((fdir / "lowres_wide").glob("*.png"))
        if not pngs or len(ts) == 0:
            return {"video_id": video_id, "error": "no frames or empty trajectory"}
        frames, fposes = [], []
        for png in pngs:
            t = frame_ts(png, video_id)
            j = int(np.argmin(np.abs(ts - t)))
            if abs(ts[j] - t) <= args.ts_tol and (fdir / "lowres_wide_intrinsics" / f"{png.stem}.pincam").is_file():
                frames.append(png)
                fposes.append(poses[j])
        if len(frames) < args.n_views:
            return {"video_id": video_id, "error": f"only {len(frames)} matched frames"}
        fposes = np.array(fposes)
        ann = scan_dir / f"{video_id}_3dod_annotation.json"
        boxes = read_boxes(ann, args.box_scale) if ann.exists() else []
        cents = np.array([b[1] for b in boxes]) if boxes else np.zeros((0, 3))

        if args.up_axis == "auto":
            axis, sign, conf = detect_up(fposes, cents)
        else:
            axis, sign, conf = args.up_axis[-1], (-1.0 if args.up_axis.startswith("-") else 1.0), float("nan")
        A = np.eye(4)
        A[:3, :3] = align_up(axis, sign)
        fposes_w = A @ fposes                          # world now +z up
        corners_w = np.array([np.vstack([b[1], b[2]]) for b in boxes]) if boxes else np.zeros((0, 9, 3))
        if len(corners_w):
            corners_w = corners_w @ A[:3, :3].T

        sel = farthest_point(fposes_w, args.n_views, args.fps_alpha)
        ks = [upright_k(fposes_w[i, :3, :3]) for i in sel]
        k = Counter(ks).most_common(1)[0][0]

        counts = np.zeros(len(CLASSES), dtype=int)
        labels = [b[0] for b in boxes]
        unknown = sorted({l for l in labels if l not in CLASSES})
        cls_idx = np.array([CLASSES.index(l) if l in CLASSES else -1 for l in labels])
        for c in cls_idx[cls_idx >= 0]:
            counts[c] += 1

        vis, sel_poses, rel = [], [], []
        for i in sel:
            png = frames[i]
            intr = read_pincam(fdir / "lowres_wide_intrinsics" / f"{png.stem}.pincam")
            v = np.zeros(len(CLASSES), dtype=bool)
            if len(corners_w):
                obj_vis = visible(corners_w, fposes_w[i], intr)
                for c in np.unique(cls_idx[(cls_idx >= 0) & obj_vis]):
                    v[c] = True
            vis.append(v.tolist())
            sel_poses.append(rotate_camera(fposes_w[i], k).tolist())
            rel.append(str(png.relative_to(args.root)))

        m = meta.get(video_id, {})
        return {
            "video_id": video_id, "fold": m.get("fold", fold), "visit_id": m.get("visit_id", ""),
            "sky_direction": m.get("sky_direction", ""), "frames": rel, "poses": sel_poses,
            "rot_k": int(k), "rot_k_agreement": ks.count(k) / len(ks),
            "up_axis": f"{'-' if sign < 0 else '+'}{axis}", "up_conf": conf,
            "counts": counts.tolist(), "vis": vis, "unknown_labels": unknown,
            "n_matched_frames": len(frames), "n_boxes": len(boxes),
        }
    except Exception as e:  # noqa: BLE001 - report and continue
        return {"video_id": video_id, "error": f"{type(e).__name__}: {e}"}


def inspect(items, args, meta):
    """Diagnostics to fix conventions before the full run.

    Two independent cues separate OpenCV from OpenGL camera axes (they differ
    by a 180-degree turn about camera x):
      * frustum fraction: scanning cameras face furniture, so the right
        convention puts many more boxes in front of the camera;
      * upright k vs metadata sky_direction: for sensors held upright or
        upside down the two conventions give k values 2 apart; for sideways
        sensors they agree, so this cue only helps on some scans.
    Returns {video_id: {convention: frustum_fraction}}.
    """
    print(f"inspecting {len(items)} scans")
    summary = {}
    for video_id, fold, scan_dir in items:
        summary[video_id] = {}
        fdir = scan_dir / f"{video_id}_frames"
        print(f"\n== {video_id} ({fold}) files: {sorted(p.name for p in scan_dir.iterdir())[:8]}")
        ts, poses = read_traj(fdir / "lowres_wide.traj")
        ann = scan_dir / f"{video_id}_3dod_annotation.json"
        boxes = read_boxes(ann, args.box_scale) if ann.exists() else []
        print(f"   traj poses {len(ts)}, pngs {len(list((fdir / 'lowres_wide').glob('*.png')))}, "
              f"boxes {len(boxes)}, labels {Counter(b[0] for b in boxes).most_common(5)}")
        cents = np.array([b[1] for b in boxes]) if boxes else np.zeros((0, 3))
        corners = np.array([np.vstack([b[1], b[2]]) for b in boxes]) if boxes else None
        pngs = sorted((fdir / "lowres_wide").glob("*.png"))
        pngs = pngs[:: max(1, len(pngs) // 50)]
        for name, conv in [("opencv", np.eye(4)), ("opengl", GL_TO_CV)]:
            P = poses @ conv
            axis, sign, conf = detect_up(P, cents)
            hits = []
            if corners is not None:
                for png in pngs:
                    j = int(np.argmin(np.abs(ts - frame_ts(png, video_id))))
                    intr = read_pincam(fdir / "lowres_wide_intrinsics" / f"{png.stem}.pincam")
                    hits.append(visible(corners, P[j], intr).mean())
            A = np.eye(4)
            A[:3, :3] = align_up(axis, sign)
            ks = Counter(upright_k((A @ P[j])[:3, :3]) for j in range(0, len(P), 10))
            summary[video_id][name] = float(np.mean(hits)) if hits else float("nan")
            print(f"   [{name}] up {'-' if sign < 0 else '+'}{axis} (conf {conf:.2f}), "
                  f"mean fraction of boxes in frustum {np.mean(hits) if hits else float('nan'):.3f}, "
                  f"upright k votes {dict(ks)}")
        print(f"   metadata: {meta.get(video_id, 'not found')}")
    print("\nPick the convention with the higher frustum fraction; check that up axis and "
          "rot k agree with sky_direction across scans, then fix --camera-convention/--up-axis.")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/arkit_manifest.jsonl"))
    ap.add_argument("--metadata", default=None, help="ARKitScenes metadata.csv (visit_id, sky_direction)")
    ap.add_argument("--n-views", type=int, default=32)
    ap.add_argument("--fps-alpha", type=float, default=1.0, help="metres per unit (1-cos) in FPS distance")
    ap.add_argument("--ts-tol", type=float, default=0.05)
    ap.add_argument("--box-scale", type=float, default=1.0, help="obbAligned units -> metres")
    ap.add_argument("--camera-convention", choices=["opencv", "opengl"], default="opencv")
    # ARKitScenes 3DOD worlds are z-up: verified on real scans, the sky_direction-implied
    # image-up averages to +z with 0.8-0.96 consistency. "auto" guesses per scan (unreliable).
    ap.add_argument("--up-axis", default="+z", help="+z (ARKitScenes) | auto | +x | -y ...")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--inspect", type=int, default=0, help="print diagnostics for N scans and exit")
    args = ap.parse_args()

    scans = find_scans(args.root)
    if not scans:
        raise SystemExit(f"no */lowres_wide.traj found under {args.root}")
    print(f"found {len(scans)} scans; folds {Counter(s[1] for s in scans)}")
    meta = read_metadata(args.metadata)
    if args.inspect:
        inspect(scans[: args.inspect], args, meta)
        return
    if args.limit:
        scans = scans[: args.limit]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    n_ok, errors, ups, unknown = 0, [], Counter(), Counter()
    with Pool(args.workers) as pool, open(args.out, "w") as f:
        for rec in pool.imap_unordered(partial(process_scan, args=args, meta=meta), scans, chunksize=4):
            if "error" in rec:
                errors.append(rec)
                continue
            n_ok += 1
            ups[rec["up_axis"]] += 1
            unknown.update(rec["unknown_labels"])
            f.write(json.dumps(rec) + "\n")
    print(f"wrote {n_ok} scans to {args.out}; {len(errors)} errors")
    print(f"detected up axes: {dict(ups)}  (should be a single value)")
    if unknown:
        print(f"labels outside the 17 classes: {dict(unknown)}")
    for e in errors[:10]:
        print("  error:", e)


if __name__ == "__main__":
    main()
