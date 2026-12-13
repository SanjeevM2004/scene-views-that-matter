#!/usr/bin/env python3
"""Fast, occlusion-aware view selection + coverage analysis for ARKitScenes 3DOD videos.

Idea
  The scene = the room mesh voxelized (default 10 cm). A frame "sees" a voxel if the voxel
  projects into the image and agrees with the frame's depth there (occlusion test: voxels
  behind a closer surface fail). Scene coverage of a frame set S is

      f(S) = |union of voxels seen by S| / |union of voxels seen by ALL frames|

  f is monotone submodular, so greedy "pick the frame that adds the most new voxels" is
  within (1 - 1/e) of optimal at every k (and usually much closer).

Methods compared
  greedy   : greedy max-coverage on voxels (uses depth + pose)
  fps_pose : farthest-point sampling on camera position + viewing direction (pose only, no images)
  uniform  : evenly spaced in time
  random   : random frames (mean over seeds)

Outputs (per run, in --out_dir)
  --out_dir     <video_id>.json   greedy order (frame names) + coverage curves of all methods
  --results_dir summary.csv       per video: frames, voxels, k needed for 90/95/98/99% coverage, coverage at 25/50/100
                curves.png        mean coverage curve per method over the analysed videos

  python analysis/coverage_analysis.py                       # all downloaded Validation videos
  python analysis/coverage_analysis.py --video_ids 42446535 --voxel 0.05
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, so `utils` imports work
from utils.arkit import load_video  # noqa: E402
from utils.geometry import frame_voxels  # noqa: E402
from utils.paths import COVERAGE as DEFAULT_OUT, RAW_3DOD as ROOT, RESULTS as _RESULTS  # noqa: E402
from utils.selection import coverage_curve, fps_pose, greedy, incidence, k_needed, uniform_curve  # noqa: E402

RESULTS = _RESULTS / "coverage"                 # plots + summary tables

THRESHOLDS = (0.90, 0.95, 0.98, 0.99)
REPORT_K = (25, 50, 100)


# --------------------------------------------------------------------------- main
def analyse(vid: str, frames_dir: Path, args) -> dict:
    t0 = time.time()
    names, R_c2w, C, intr = load_video(frames_dir, vid)
    mesh = frames_dir.parent / f"{vid}_3dod_mesh.ply"
    vox, n_scene = frame_voxels(frames_dir, mesh, names, R_c2w, C, intr, args.voxel,
                                args.dmin, args.dmax, args.tol_abs, args.tol_rel)
    M = incidence(vox)
    t_load = time.time() - t0
    n, K = len(names), min(args.k_max, len(names))

    t1 = time.time()
    g = greedy(M, K)
    t_greedy = time.time() - t1

    rng = np.random.default_rng(0)
    rand_curves = [coverage_curve(M, rng.permutation(n)[:K]) for _ in range(args.random_seeds)]
    curves = {
        "greedy": coverage_curve(M, g),
        "fps_pose": coverage_curve(M, fps_pose(R_c2w, C, K)),
        "uniform": uniform_curve(M, K),
        "random": np.mean(rand_curves, axis=0),
    }
    return {
        "video_id": vid, "n_frames": n, "n_voxels": int(M.shape[1]),
        "mesh_voxels": n_scene, "seen_fraction_of_mesh": round(M.shape[1] / n_scene, 4),
        "time_load_s": round(t_load, 2), "time_greedy_s": round(t_greedy, 3),
        "greedy_order": [names[i] for i in g],
        "curves": {m: c.round(5).tolist() for m, c in curves.items()},
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="Validation")
    p.add_argument("--video_ids", nargs="+")
    p.add_argument("--voxel", type=float, default=0.10, help="voxel size in metres")
    p.add_argument("--dmin", type=float, default=0.1)
    p.add_argument("--dmax", type=float, default=5.0, help="ignore depth beyond this (LiDAR range)")
    p.add_argument("--tol_abs", type=float, default=0.02, help="occlusion test: base tolerance (m)")
    p.add_argument("--tol_rel", type=float, default=0.02, help="occlusion test: extra tolerance per metre of depth")
    p.add_argument("--k_max", type=int, default=150, help="longest selection to evaluate")
    p.add_argument("--random_seeds", type=int, default=5)
    p.add_argument("--out_dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--results_dir", type=Path, default=RESULTS)
    args = p.parse_args()

    split_dir = ROOT / args.split
    vids = args.video_ids or sorted(d.name for d in split_dir.iterdir() if (d / ".complete").exists())
    if not vids:
        print(f"no videos found in {split_dir}", file=sys.stderr)
        return 1
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for i, vid in enumerate(vids, 1):
        r = analyse(vid, split_dir / vid / f"{vid}_frames", args)
        (args.out_dir / f"{vid}.json").write_text(json.dumps(r))
        results.append(r)
        g = np.array(r["curves"]["greedy"])
        print(f"[{i}/{len(vids)}] {vid}: {r['n_frames']} frames, {r['n_voxels']} voxels, "
              f"greedy k95={k_needed(g, 0.95)} k99={k_needed(g, 0.99)} | "
              f"load {r['time_load_s']}s, greedy {r['time_greedy_s']}s", flush=True)

    methods = list(results[0]["curves"])
    with open(args.results_dir / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video_id", "n_frames", "n_voxels", "method"]
                   + [f"k{int(t * 100)}" for t in THRESHOLDS] + [f"cov@{k}" for k in REPORT_K])
        for r in results:
            for m in methods:
                c = np.array(r["curves"][m])
                w.writerow([r["video_id"], r["n_frames"], r["n_voxels"], m]
                           + [k_needed(c, t) for t in THRESHOLDS]
                           + [round(float(c[min(k, len(c)) - 1]), 4) for k in REPORT_K])

    # console table: median k needed and mean coverage at 50 / 100 frames
    print(f"\nvoxel={args.voxel} m, videos={len(results)}")
    print(f"{'method':10s} " + " ".join(f"{'med k' + str(int(t * 100)):>9s}" for t in THRESHOLDS)
          + " " + " ".join(f"{'cov@' + str(k):>8s}" for k in REPORT_K))
    for m in methods:
        ks = [[k_needed(np.array(r["curves"][m]), t) for r in results] for t in THRESHOLDS]
        meds = []
        for col in ks:
            valid = [k for k in col if k > 0]
            meds.append(f"{int(np.median(valid)) if len(valid) == len(col) else '>' + str(args.k_max):>9}")
        covs = [np.mean([r["curves"][m][min(k, len(r["curves"][m])) - 1] for r in results]) for k in REPORT_K]
        print(f"{m:10s} " + " ".join(meds) + " " + " ".join(f"{c:8.3f}" for c in covs))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m in methods:
        L = min(len(r["curves"][m]) for r in results)
        mean = np.mean([r["curves"][m][:L] for r in results], axis=0)
        ax.plot(np.arange(1, L + 1), mean, label=m)
    for t in (0.95, 0.99):
        ax.axhline(t, ls="--", lw=0.8, color="gray")
    ax.set_xlabel("number of frames k")
    ax.set_ylabel("coverage f(k) vs. all frames")
    ax.set_title(f"Mean voxel coverage over {len(results)} ARKitScenes rooms (voxel {args.voxel} m)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.results_dir / "curves.png", dpi=120)
    print(f"\nsaved {args.results_dir / 'summary.csv'} and {args.results_dir / 'curves.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
