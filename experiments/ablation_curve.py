"""Ablation ladder on the SAME hidden-surface protocol as experiments/frames_curve.py (greedy first-k pool frames,
k = 1, 2, 3, 5, 10, 20, all 20 test rooms), so the ablation rows are directly comparable with the main table.

Each model is read by its own probe (results/performance/<model>/probe_R.pt, threshold tuned on validation rooms
from the training split). Scores on the voxels NO given frame saw (occlusion-tested):
  fill = recall of hidden surface, prec = TP / (TP + hidden free predicted occupied), F1,
  auc  = threshold-free ROC-AUC of the probe probability, hidden surface (1) vs. hidden observed free space (0).

Rows (the history of the method, oldest first):
  dinov2                frozen DINOv2-S, views independent, no training
  dinov2_depth_distill  streaming slot memory, geometry-prior (Gaussian) assignment on distilled depth keys,
                        adaptive prefix teacher (rho 0.6 m, 95% of nearby hidden surface)
  dinov2_vggtmini       VGGT-style alternating frame/global attention, old pipeline (100-view teacher, depth KL)
  dinov2_geostream      two-stream + scene memory, old pipeline: 100-view EMA teacher, BYOL at ray points,
                        supervised depth KL + geometry KL
  dinov2_depth_ae       as geostream, depth KL replaced by cosine distillation of the frozen depth autoencoder
  dinov2_depth_fuse     ours: + geometry-prior cross-view attention + near-hidden questions + threshold teacher

  python experiments/ablation_curve.py     ->  results/fair_eval/ablation_curve.json   (resumable per model, room)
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

from eval.probe import OccupancyProbe  # noqa: E402
from fair_eval import auc, room_list  # noqa: E402
from frames_curve import KS, scores  # noqa: E402
from models import get_model  # noqa: E402
from utils.gpu import limit_gpu  # noqa: E402
from utils.room import Room  # noqa: E402
from utils.scene_viz import predict  # noqa: E402

PACKS = ROOT / "data" / "processed" / "packs"
OUT = ROOT / "results" / "fair_eval" / "ablation_curve.json"
MODELS = ("dinov2", "dinov2_depth_distill", "dinov2_vggtmini", "dinov2_geostream", "dinov2_depth_ae",
          "dinov2_depth_fuse")


@torch.no_grad()
def main():
    warnings.filterwarnings("ignore")
    limit_gpu(0.25)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    rooms = room_list("test")
    only = [a for a in sys.argv[1:] if not a.startswith("--")]
    for name in (only or MODELS):
        R = res.setdefault(name, {})
        todo = [v for v in rooms if v not in R]
        if not todo:
            continue
        model = get_model(name).cuda().eval()
        pr = OccupancyProbe(model.out_dim + getattr(model, "query_dim", 0), 128).cuda()
        pr.load_state_dict(torch.load(ROOT / "results" / "performance" / name / "probe_R.pt", map_location="cuda"))
        pr.eval()
        for vid in todo:
            rm = Room(PACKS / vid, "cuda", model.token_cache)
            n_occ = len(rm.occ)
            out = {}
            for k in KS:
                S = np.arange(k)
                r = predict(rm, model, pr, S)
                s = scores(r["P"], r["seen"], r["seen_free"], n_occ)
                hid, hidf = ~r["seen"], ~r["seen_free"]
                y = np.r_[np.ones(hid.sum(), bool), np.zeros(hidf.sum(), bool)]
                s["auc"] = auc(y, np.r_[r["p"][:n_occ][hid], r["p"][n_occ:][hidf]])
                out[str(k)] = s
                del r
            R[vid] = out
            OUT.write_text(json.dumps(res))
            print(f"  {name:22s} {vid} ({len(R)}/{len(rooms)})  k10 f1 {out['10']['f1']:.3f} auc {out['10']['auc']:.3f}",
                  flush=True)
            del rm
            torch.cuda.empty_cache()
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
