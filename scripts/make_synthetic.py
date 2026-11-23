"""Synthetic feature store for plumbing tests only (no conclusions!).

Each scene: random objects in a 6x6 m room; 32 cameras at random positions
looking horizontally. A view's "feature" = sum of class embeddings of objects
inside its field of view (weighted by 1/distance) + scene style + noise.
So unseen views are predictable from pose + other views, and object presence
is partly hidden from any small subset of views.

  python scripts/make_synthetic.py --out data/synthetic --n-scans 400
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mvfp import CLASSES  # noqa: E402


def camera(pos, yaw):
    f = np.array([np.cos(yaw), np.sin(yaw), 0.0])     # forward (z_cam)
    d = np.array([0.0, 0.0, -1.0])                     # down (y_cam)
    r = np.cross(d, f)                                 # right (x_cam) = y x z
    T = np.eye(4)
    T[:3, :3] = np.stack([r, d, f], axis=1)
    T[:3, 3] = pos
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-scans", type=int, default=400)
    ap.add_argument("--n-views", type=int, default=32)
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    C, V, D = len(CLASSES), args.n_views, args.dim
    emb = rng.normal(size=(C, D)) / np.sqrt(D) * 4
    cls = np.zeros((args.n_scans, V, D), np.float16)
    poses = np.zeros((args.n_scans, V, 4, 4), np.float32)
    counts = np.zeros((args.n_scans, C), np.int32)
    vis = np.zeros((args.n_scans, V, C), bool)
    for s in range(args.n_scans):
        n_obj = rng.integers(3, 10)
        oc = rng.integers(0, C, n_obj)
        op = rng.uniform(0, 6, (n_obj, 2))
        style = rng.normal(size=D) / np.sqrt(D)
        np.add.at(counts[s], oc, 1)
        for v in range(V):
            pos = np.array([*rng.uniform(0.5, 5.5, 2), rng.uniform(1.2, 1.6)])
            yaw = rng.uniform(-np.pi, np.pi)
            T = camera(pos, yaw)
            rel = op - pos[:2]
            dist = np.linalg.norm(rel, axis=1) + 1e-6
            ang = np.abs((np.arctan2(rel[:, 1], rel[:, 0]) - yaw + np.pi) % (2 * np.pi) - np.pi)
            seen = (ang < np.radians(35)) & (dist < 5)
            x = style + rng.normal(size=D) * 0.05
            for c, dd in zip(oc[seen], dist[seen]):
                x = x + emb[c] / (1 + dd)
                vis[s, v, c] = True
            cls[s, v], poses[s, v] = x, T
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "cls.npy", cls)
    np.save(args.out / "poses.npy", poses)
    np.save(args.out / "counts.npy", counts)
    np.save(args.out / "presence.npy", (counts > 0).astype(np.uint8))
    np.save(args.out / "vis.npy", vis)
    folds = ["Training"] * int(args.n_scans * 0.8) + ["Validation"] * (args.n_scans - int(args.n_scans * 0.8))
    meta = {"video_ids": [f"syn{i}" for i in range(args.n_scans)], "folds": folds,
            "visit_ids": [f"v{i // 2}" for i in range(args.n_scans)], "classes": CLASSES,
            "synthetic": True}
    (args.out / "meta.json").write_text(json.dumps(meta))
    print(f"wrote synthetic store to {args.out}")


if __name__ == "__main__":
    main()
