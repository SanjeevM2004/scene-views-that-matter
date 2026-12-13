"""Test-room depth accuracy of the depth-supervision variants (same protocol as experiments/trained_objectives.py exp A):
first 10 pool frames given together, the model's patch depth (14 x 18, expected depth of its 32-bin distribution)
vs. LiDAR at the same patch level (LiDAR read on the evaluation side only, never by a model).

  dinov2_geostream   supervised depth KL (histogram)            old BYOL pipeline
  dinov2_depth_ae    cosine distillation of the frozen depth AE  old BYOL pipeline
  dinov2_depth_fuse  ours (AE distillation, final pipeline)

  python experiments/depth_eval.py   ->  results/fair_eval/depth_eval.json  (mean / std over rooms)
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from fair_eval import room_list  # noqa: E402
from models import get_model  # noqa: E402
from trained_objectives import depth_stats, expected_depth, patch_depth_gt  # noqa: E402
from utils.depth import sensor_depth  # noqa: E402
from utils.gpu import limit_gpu  # noqa: E402
from utils.room import Room  # noqa: E402

PACKS = ROOT / "data" / "processed" / "packs"
OUT = ROOT / "results" / "fair_eval" / "depth_eval.json"


@torch.no_grad()
def main():
    warnings.filterwarnings("ignore")
    limit_gpu(0.25)
    res = {}
    for name in ("dinov2_geostream", "dinov2_depth_ae", "dinov2_depth_fuse"):
        model = get_model(name).cuda().eval()
        rows = []
        for vid in room_list("test"):
            rm = Room(PACKS / vid, "cuda", model.token_cache)
            S = np.arange(10)
            gt = patch_depth_gt(sensor_depth(rm.pack)[S])
            pred = expected_depth(model(rm.views(S))["depth"].cpu().numpy())
            rows.append(depth_stats(pred, gt))
            del rm
        res[name] = {m: (float(np.mean([r[m] for r in rows])), float(np.std([r[m] for r in rows], ddof=1)))
                     for m in ("absrel", "delta1", "rmse")}
        print(name, res[name], flush=True)
        del model
        torch.cuda.empty_cache()
    OUT.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
