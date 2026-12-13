"""Cost of the cross-view mixer as the number of frames grows: our geometry-prior attention vs. the VGGT / CUT3R /
Point3R mixers in the SAME pipeline (models/mixers.py). One test room with >= 100 pool frames; the model gets the
first k frames (cached tokens; encoder cost excluded and identical for all). bf16 autocast (flash / memory-efficient
SDPA for the global attention, so its MEMORY is linear and its COMPUTE quadratic). Median of 5 timed runs after 2
warm-ups. Mixer time = wall time inside model.mix (CUDA-synchronised); total = whole forward pass.

  python experiments/bench_mixers.py   ->  results/fair_eval/bench_mixers.json
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from fair_eval import room_list  # noqa: E402
from models import get_model  # noqa: E402
from utils.gpu import limit_gpu  # noqa: E402
from utils.room import Room  # noqa: E402

PACKS = ROOT / "data" / "processed" / "packs"
OUT = ROOT / "results" / "fair_eval" / "bench_mixers.json"
MODELS = {"ours": "dinov2_depth_fuse", "mix_vggt": "dinov2_mix_vggt", "mix_cut3r": "dinov2_mix_cut3r",
          "mix_point3r": "dinov2_mix_point3r"}
KS = (5, 10, 20, 40, 70, 100)


@torch.no_grad()
def main():
    warnings.filterwarnings("ignore")
    limit_gpu(0.3)
    vid = next(v for v in room_list("test") if len(np.load(PACKS / v / "pack.npz")["names"]) >= 100)
    res = {"room": vid, "ks": KS}
    for key, name in MODELS.items():
        model = get_model(name).cuda().eval()
        rm = Room(PACKS / vid, "cuda", model.token_cache)
        t_mix = []
        orig = model.mix

        def timed(*a, **kw):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            out = orig(*a, **kw)
            torch.cuda.synchronize(); t_mix.append(time.perf_counter() - t0)
            return out
        model.mix = timed
        rows = {}
        for k in KS:
            views = rm.views(np.arange(k))
            try:
                tot, mix = [], []
                for rep in range(7):
                    t_mix.clear()
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize(); t0 = time.perf_counter()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        model(views)
                    torch.cuda.synchronize()
                    if rep >= 2:
                        tot.append(time.perf_counter() - t0); mix.append(sum(t_mix))
                rows[k] = dict(total_ms=1000 * float(np.median(tot)), mix_ms=1000 * float(np.median(mix)),
                               peak_gb=torch.cuda.max_memory_allocated() / 2**30)
            except torch.OutOfMemoryError:
                rows[k] = None
                torch.cuda.empty_cache()
            print(f"  {key:12s} k={k:3d} {rows[k]}", flush=True)
        res[key] = rows
        del model, rm
        torch.cuda.empty_cache()
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
