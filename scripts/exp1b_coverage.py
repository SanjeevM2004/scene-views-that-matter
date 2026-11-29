"""Exp1b step 1: how much of a held-out view do K context views NOT see? (CPU only)

Per scan: fix --n-targets held-out views out of the 32 manifest views (seeded); the
remaining views are the context pool. For each K and rep, draw K context views from
the pool (seeded, identical for every later model) and label every target pixel:
  unseen      : no context view sees its 3D point (occlusion-aware, 2 cm + 2% depth rule)
  out-of-view : no context frustum even contains it (ignores occlusion; lower bound)
Labels are pooled to the 8x6 cell grid of the pooled DINOv2 patches (upright).
Ground-truth depth is used ONLY to make these labels.

Saves --out (npz) for later steps: targets, context subsets, cell labels, cell depth
of all 32 views. Prints the decision table: % unseen vs K.

  python scripts/exp1b_coverage.py --manifest data/exp1b/pilot.jsonl --root $DATA/3dod \
      --out data/exp1b/coverage.npz --workers 32
"""
import argparse
import json
import sys
import zlib
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mvfp.depth import cell_depth, load_scan, scan_coverage  # noqa: E402


def make_split(n_views: int, n_targets: int, ks, reps: int, seed: int, video_id: str):
    """Deterministic per scan: target views, context pool, and K-subsets of the pool."""
    rng = np.random.default_rng([seed, int(video_id) if video_id.isdigit() else zlib.crc32(video_id.encode())])
    perm = rng.permutation(n_views)
    targets, pool = np.sort(perm[:n_targets]), np.sort(perm[n_targets:])
    subsets = [[np.sort(rng.choice(pool, k, replace=False)) for _ in range(reps)] for k in ks]
    return targets, pool, subsets


def process(rec, args):
    try:
        views = load_scan(rec, args.root, args.dmax, args.min_conf)
        targets, pool, subsets = make_split(len(views), args.n_targets, args.ks, args.reps, args.seed, rec["video_id"])
        cov = scan_coverage(views, rec["rot_k"], targets, pool, subsets, args.stride,
                            args.tol_abs, args.tol_rel, args.dmax, args.cell_min_valid)
        cd = np.stack([cell_depth(v, rec["rot_k"]) for v in views])            # [V, rows, cols]
        sub = np.full((len(args.ks), args.reps, max(args.ks)), -1, np.int16)
        for ki, ss in enumerate(subsets):
            for r, s in enumerate(ss):
                sub[ki, r, : len(s)] = s
        return {"video_id": rec["video_id"], "fold": Path(rec["frames"][0]).parts[0], "targets": targets,
                "subsets": sub, "pix": cov["pix"], "cells": cov["cells"], "grid": cd.shape[1:],
                "cell_depth": cd.reshape(len(views), -1).astype(np.float16),
                "valid_frac": float(np.mean([v["valid"].mean() for v in views]))}
    except FileNotFoundError as e:
        return {"video_id": rec["video_id"], "error": f"missing {e.filename}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/exp1b/coverage.npz"))
    ap.add_argument("--n-targets", type=int, default=8)
    ap.add_argument("--ks", type=int, nargs="+", default=[2, 4, 8, 16, 24])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stride", type=int, default=2, help="pixel sampling stride for the labels")
    ap.add_argument("--dmax", type=float, default=5.0)
    ap.add_argument("--min-conf", type=int, default=2, help="ARKit confidence: 0 low, 1 medium, 2 high")
    ap.add_argument("--tol-abs", type=float, default=0.02)
    ap.add_argument("--tol-rel", type=float, default=0.02)
    ap.add_argument("--cell-min-valid", type=float, default=0.25, help="min fraction of valid pixels for a labelled cell")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    recs = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    if args.limit:
        recs = recs[: args.limit]
    n_pool = 32 - args.n_targets
    assert max(args.ks) <= n_pool, f"K={max(args.ks)} > pool of {n_pool} context views"

    with Pool(args.workers) as pool:
        res = pool.map(partial(process, args=args), recs, chunksize=1)
    errs = [r for r in res if "error" in r]
    res = [r for r in res if "error" not in r]
    for e in errs[:10]:
        print("  skipped:", e)
    if not res:
        raise SystemExit("no scans processed")

    # ------------------------------------------------------------ table
    print(f"\n{len(res)} scans ({len(errs)} skipped); {args.n_targets} targets/scan, {args.reps} context draws per K; "
          f"mean valid-depth fraction {np.mean([r['valid_frac'] for r in res]):.2f}")
    print("% of valid target pixels / cells, mean ± sd over scans")
    print(f"{'fold':11s} {'K':>3s}  {'unseen px':>14s}  {'out-of-view px':>14s}  {'unseen cells':>14s}")
    for fold in sorted({r["fold"] for r in res}):
        rr = [r for r in res if r["fold"] == fold]
        for ki, k in enumerate(args.ks):
            un = [r["pix"][ki, :, :, 1].sum() / max(r["pix"][ki, :, :, 0].sum(), 1) for r in rr]
            ov = [r["pix"][ki, :, :, 2].sum() / max(r["pix"][ki, :, :, 0].sum(), 1) for r in rr]
            cl = [(r["cells"][ki] == 1).sum() / max((r["cells"][ki] >= 0).sum(), 1) for r in rr]
            fmt = lambda x: f"{100 * np.mean(x):5.1f} ± {100 * np.std(x):4.1f}"  # noqa: E731
            print(f"{fold:11s} {k:3d}  {fmt(un):>14s}  {fmt(ov):>14s}  {fmt(cl):>14s}")

    # ------------------------------------------------------------ save
    grids = {r["grid"] for r in res}
    print(f"cell grids (rows, cols): {sorted(grids)}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        video_ids=np.array([r["video_id"] for r in res]), folds=np.array([r["fold"] for r in res]),
        grid=np.array([r["grid"] for r in res], np.int8), ks=np.array(args.ks), targets=np.stack([r["targets"] for r in res]),
        subsets=np.stack([r["subsets"] for r in res]), pix=np.stack([r["pix"] for r in res]),
        cells=np.stack([r["cells"] for r in res]), cell_depth=np.stack([r["cell_depth"] for r in res]),
        config=json.dumps({k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}),
    )
    print(f"saved {args.out}")
    print("Decision: unseen cells at K=4 >= ~20% and falling with K -> step 2 (raw-view depth probe). "
          "Near 0 -> the 32-view pool overlaps too much; change the pool before building anything.")


if __name__ == "__main__":
    main()
