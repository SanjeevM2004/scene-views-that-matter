"""Size of the threshold-based teacher view set on TRAINING rooms (same sampling code as eval/train_fuse.py).

  python experiments/teacher_stats.py  ->  results/fair_eval/teacher_stats.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from utils.dataset import complete_packs, few_and_all, split_packs  # noqa: E402
from utils.hidden_targets import near_hidden_questions, near_radius, observed_by, teacher_views  # noqa: E402

PACKS = ROOT / "data" / "processed" / "packs"


def main(draws=4):
    train, _ = split_packs(complete_packs(PACKS))
    rng = np.random.default_rng(0)
    rows = []
    for p in train:
        with np.load(p / "pack.npz") as z:
            occ, free = z["occ"], z["free"]
            ov, fv = (z["occ_vis_ptr"], z["occ_vis_idx"]), (z["free_vis_ptr"], z["free_vis_idx"])
        P = len(ov[0]) - 1
        pool = (observed_by(*ov, len(occ), range(P)), observed_by(*fv, len(free), range(P)))
        rad = near_radius(occ)
        for _ in range(draws):
            few = few_and_all(P, rng, 20)["few"]
            X, y, h, st = near_hidden_questions(occ, free, ov, fv, few, rad, 1024, rng, pool)
            T = teacher_views(few, ov, fv, st.pop("asked_occ"), st.pop("asked_free"), len(occ), len(free))
            rows.append(dict(k=len(few), T=len(T), extra=len(T) - len(few), P=P))
    k = np.array([r["k"] for r in rows]); T = np.array([r["T"] for r in rows]); e = T - k
    res = dict(n=len(rows), rooms=len(train), T_mean=float(T.mean()), T_median=float(np.median(T)),
               extra_mean=float(e.mean()), extra_max=int(e.max()), share_cap32=float((e >= 32).mean()),
               T_over_pool=float((T / np.array([r["P"] for r in rows])).mean()),
               by_k={b: float(T[(k >= lo) & (k <= hi)].mean()) for b, (lo, hi) in
                     {"1-2": (1, 2), "3-5": (3, 5), "6-10": (6, 10), "11-20": (11, 20)}.items()})
    print(res)
    (ROOT / "results" / "fair_eval" / "teacher_stats.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
