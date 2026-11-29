"""Exp1b step 1: is depth + pose handling correct? (CPU only)

1. Reprojection. For each manifest view, back-project its depth with the raw pose and
   project it into the nearest other manifest view; compare with the depth measured
   there. Reported next to a CONTROL where the source pose is deliberately wrong
   (rotated 90 degrees about its optical axis, i.e. a rot_k bug). Correct handling
   gives a small median error (a few cm, ARKit depth noise); the control must be
   far worse, otherwise the test cannot detect a bug.
2. Overlays. Upright RGB | upright depth | blend with the 8x6 (or 6x8) cell grid that
   matches the pooled DINOv2 patch grid, for a few scans. Check by eye that depth
   edges line up with image edges.

  python scripts/exp1b_depth_check.py --manifest data/exp1b/pilot.jsonl --root $DATA/3dod \
      --n-scans 30 --out-dir data/exp1b/check
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mvfp.depth import CELL, frame_paths, load_scan, pose_distance, reprojection_error, rot_z90  # noqa: E402


def colorize(depth: np.ndarray, valid: np.ndarray, dmax: float) -> np.ndarray:
    """Jet-like colours, invalid pixels black. -> uint8 [H,W,3]."""
    x = np.clip(depth / dmax, 0, 1)
    rgb = np.stack([np.clip(1.5 - np.abs(4 * x - s), 0, 1) for s in (3, 2, 1)], -1)
    rgb[~valid] = 0
    return (rgb * 255).astype(np.uint8)


def overlay_sheet(rec, views, root: Path, dmax: float, idx=(0, 8, 16, 24)) -> Image.Image:
    rows = []
    k = rec["rot_k"]
    for i in idx:
        rgb = np.asarray(Image.open(frame_paths(root, rec["frames"][i])["rgb"]).convert("RGB"))
        v = views[i]
        if rgb.shape[:2] != v["depth"].shape:
            rgb = np.asarray(Image.fromarray(rgb).resize(v["depth"].shape[::-1], Image.BILINEAR))
        rgb_u = np.rot90(rgb, k)
        dep_u = np.rot90(colorize(v["depth"], v["valid"], dmax), k)
        blend = Image.fromarray(((rgb_u.astype(np.float32) + dep_u) / 2).astype(np.uint8))
        draw = ImageDraw.Draw(blend)
        H, W = rgb_u.shape[:2]
        for x in range(0, W + 1, CELL):
            draw.line([(x, 0), (x, H)], fill=(255, 255, 255))
        for y in range(0, H + 1, CELL):
            draw.line([(0, y), (W, y)], fill=(255, 255, 255))
        rows.append(np.concatenate([rgb_u, dep_u, np.asarray(blend)], 1))
    w = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 4), (0, w - r.shape[1]), (0, 0))) for r in rows]
    return Image.fromarray(np.concatenate(rows, 0))


def check_scan(rec, root: Path, args):
    views = load_scan(rec, root, args.dmax, args.min_conf)
    errs, ctrl, base, valid_frac = [], [], [], []
    for i, v in enumerate(views):
        j = min((j for j in range(len(views)) if j != i), key=lambda j: pose_distance(v["T"], views[j]["T"]))
        base.append(np.linalg.norm(v["T"][:3, 3] - views[j]["T"][:3, 3]))
        valid_frac.append(v["valid"].mean())
        errs.append(reprojection_error(v, views[j], args.stride, args.dmax))
        bad = dict(v)
        bad["T"] = v["T"].copy()
        bad["T"][:3, :3] = v["T"][:3, :3] @ rot_z90(1)       # simulated rotation bug
        ctrl.append(reprojection_error(bad, views[j], args.stride, args.dmax))
    e, c = np.concatenate(errs), np.concatenate(ctrl)
    return {
        "video_id": rec["video_id"], "rot_k": rec["rot_k"],
        "has_conf": all(v["has_conf"] for v in views),
        "valid_frac": float(np.mean(valid_frac)),
        "nn_baseline_m": float(np.median(base)),
        "median_err_cm": float(np.median(e) * 100) if len(e) else float("nan"),
        "frac_err_lt_5cm": float(np.mean(e < 0.05)) if len(e) else float("nan"),
        "ctrl_median_err_cm": float(np.median(c) * 100) if len(c) else float("nan"),
        "n_points": int(len(e)),
    }, views


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--n-scans", type=int, default=30)
    ap.add_argument("--n-overlay", type=int, default=4, help="scans to draw overlays for")
    ap.add_argument("--out-dir", type=Path, default=Path("data/exp1b/check"))
    ap.add_argument("--dmax", type=float, default=5.0)
    ap.add_argument("--min-conf", type=int, default=2)
    ap.add_argument("--stride", type=int, default=2)
    args = ap.parse_args()

    recs = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    recs = recs[: args.n_scans]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for n, rec in enumerate(recs):
        try:
            row, views = check_scan(rec, args.root, args)
        except FileNotFoundError as e:
            print(f"  {rec['video_id']}: missing file ({e.filename}), skipped")
            continue
        rows.append(row)
        print(f"{row['video_id']} k={row['rot_k']} valid {row['valid_frac']:.2f} nn {row['nn_baseline_m']:.2f} m | "
              f"median err {row['median_err_cm']:.1f} cm, <5cm {row['frac_err_lt_5cm']:.2f} | "
              f"control {row['ctrl_median_err_cm']:.1f} cm", flush=True)
        if n < args.n_overlay:
            overlay_sheet(rec, views, args.root, args.dmax).save(args.out_dir / f"overlay_{rec['video_id']}.png")
    if not rows:
        raise SystemExit("no scans checked")
    (args.out_dir / "reprojection.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    med = np.median([r["median_err_cm"] for r in rows])
    ctrl = np.median([r["ctrl_median_err_cm"] for r in rows])
    print(f"\n{len(rows)} scans: median reprojection error {med:.1f} cm (control {ctrl:.1f} cm), "
          f"mean valid depth fraction {np.mean([r['valid_frac'] for r in rows]):.2f}, "
          f"confidence maps present in {sum(r['has_conf'] for r in rows)}/{len(rows)} scans")
    ok = med < 5.0 and ctrl > 3 * med
    print("PASS" if ok else "CHECK", "- expected: a few cm, and the control several times worse.")
    print(f"overlays: {args.out_dir}/overlay_*.png (depth edges should match image edges; grid = DINOv2 cells)")


if __name__ == "__main__":
    main()
