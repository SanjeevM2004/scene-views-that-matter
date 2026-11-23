"""Quick health report for a feature store (run after extract_features.py).

  python scripts/inspect_features.py data/arkit_features

Reports shapes/finiteness, class frequencies, how many present classes a random
K-view subset actually sees (the headroom for recovering unseen objects), and how
much CLS variance the top-d PCA directions capture (decides model width d).
"""
import json
import sys
from pathlib import Path

import numpy as np

d = Path(sys.argv[1])
c = np.load(d / "cls.npy", mmap_mode="r")
p = np.load(d / "presence.npy")
v = np.load(d / "vis.npy")
m = json.loads((d / "meta.json").read_text())
n, nv, dim = c.shape
sample = np.asarray(c[: min(n, 2000)], dtype=np.float32)
print(f"cls {c.shape} finite={np.isfinite(sample).all()} mean-norm={np.linalg.norm(sample, axis=-1).mean():.1f}")
print("folds:", {f: m["folds"].count(f) for f in sorted(set(m["folds"]))})
print(f"classes per scan: {p.sum(1).mean():.2f}")
print("scans containing class:", dict(zip(m["classes"], p.sum(0).astype(int).tolist())))
rng = np.random.default_rng(0)
for k in (2, 4, 8, 16):
    frac = np.mean([(v[i, rng.permutation(nv)[:k]].any(0) & (p[i] > 0)).sum() / max(1, p[i].sum())
                    for i in range(n)])
    print(f"present classes visible in {k:2d} random views: {frac:.3f}")
x = sample.reshape(-1, dim)
x = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
x = x[rng.permutation(len(x))[:20000]]
ev = np.cumsum(np.linalg.svd(x - x.mean(0), compute_uv=False) ** 2)
ev /= ev[-1]
print(f"CLS variance in top-d PCA directions (n={len(x)}):",
      {k: round(float(ev[k - 1]), 3) for k in (32, 64, 128, 256, 384) if k <= len(ev)})
