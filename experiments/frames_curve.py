"""Frame-by-frame curves over ALL test rooms: as the first k pool frames are given (k = 1, 2, 3, 5, 10, 20), how much
of the surface NO given frame saw does each method fill in (recall), how much of its fill is real (precision), F1.
Methods: ours (probe at its validation threshold), the paper-recipe baselines (own cameras / true cameras), and the
position-only control. Unseen = every scanned voxel not observed by the given frames (occlusion-tested).

  python experiments/frames_curve.py            # -> results/fair_eval/frames_curve.json (resumable per room)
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

from baseline_views import BASE, baseline_pred  # noqa: E402
from eval.probe import OccupancyProbe  # noqa: E402
from fair_eval import room_list  # noqa: E402
from models import get_model  # noqa: E402
from models.faithful import FAITHFUL  # noqa: E402
from utils.faithful import Rooms  # noqa: E402
from utils.gpu import limit_gpu  # noqa: E402
from utils.paths import CHECKPOINTS  # noqa: E402
from utils.room import Room  # noqa: E402
from utils.scene_viz import predict  # noqa: E402
from utils.voxels import pack_keys  # noqa: E402

PACKS = ROOT / "data" / "processed" / "packs"
RUN = ROOT / "results" / "performance" / "dinov2_depth_fuse"
OUT = ROOT / "results" / "fair_eval" / "frames_curve.json"
KS = (1, 2, 3, 5, 10, 20)


def scores(P, seen, seen_free, n_occ):
    po, pf = P[:n_occ], P[n_occ:]
    hid, hidf = ~seen, ~seen_free
    tp, fp = (po & hid).sum(), (pf & hidf).sum()
    rec = tp / max(hid.sum(), 1)
    prec = tp / max(tp + fp, 1)
    return dict(fill=float(rec), prec=float(prec), f1=float(2 * prec * rec / max(prec + rec, 1e-9)))


@torch.no_grad()
def main():
    warnings.filterwarnings("ignore")
    limit_gpu(0.25)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    ours = get_model("dinov2_depth_fuse").cuda().eval()
    pr = {}
    for key, run, model in (("ours", RUN, ours), ("control", RUN, None)):
        dim = (model.out_dim + model.query_dim) if model else 0
        pr[key] = OccupancyProbe(dim, 128).cuda()
        pr[key].load_state_dict(torch.load(run / f"probe_{'R' if model else 'B'}.pt", map_location="cuda"))
        pr[key].eval()
    base = {}
    for key, (fname, *_) in BASE.items():
        m = FAITHFUL[fname]().cuda().eval()
        m.load_state_dict(torch.load(CHECKPOINTS / fname / "model.pt", map_location="cuda", weights_only=False)["model"])
        base[key] = m
    for vid in room_list("test"):
        if vid in res:
            continue
        rm = Room(PACKS / vid, "cuda", ours.token_cache)
        rooms = Rooms([PACKS / vid], depth=False)
        vox = float(np.load(rm.pack / "pack.npz")["voxel"])
        keys_X = pack_keys(np.floor(rm.X.cpu().numpy() / vox).astype(np.int64))
        n_occ = len(rm.occ)
        out = {}
        for k in KS:
            S = np.arange(k)
            cs, cf = rm.observed_counts(S)
            seen, seen_free = cs > 0, cf > 0
            row = {}
            for key, model in (("ours", ours), ("control", None)):
                r = predict(rm, model, pr[key], S)
                row[key] = scores(r["P"], seen, seen_free, n_occ)
                del r
            for key, m in base.items():
                bp = baseline_pred(m, rooms, rm, S, keys_X, vox)
                if bp["own"] is not None:
                    row[f"{key}_own"] = scores(bp["own"]["P"], seen, seen_free, n_occ)
                    row[f"{key}_own"].update(err_c=bp["own"]["err_c"], err_r=bp["own"]["err_r"])
                row[f"{key}_true"] = scores(bp["true"]["P"], seen, seen_free, n_occ)
            row["seen_frac"] = float(seen.mean())
            out[str(k)] = row
        res[vid] = out
        OUT.write_text(json.dumps(res))
        print(f"  {vid} ({len(res)} rooms)  k=10 fill: " +
              " ".join(f"{m} {v['fill']:.2f}" for m, v in out["10"].items() if isinstance(v, dict)), flush=True)
        del rm
        torch.cuda.empty_cache()


PIPELINE = {"mix_vggt": "dinov2_mix_vggt", "mix_cut3r": "dinov2_mix_cut3r", "mix_point3r": "dinov2_mix_point3r"}


@torch.no_grad()
def add_pipeline():
    """Same curves for the baseline architectures trained in OUR pipeline (models/mixers.py), each read by its own
    probe; added to the rooms already in frames_curve.json (resumable per room and model)."""
    warnings.filterwarnings("ignore")
    limit_gpu(0.25)
    res = json.loads(OUT.read_text())
    for key, name in PIPELINE.items():
        todo = [v for v in res if key not in res[v]["1"]]
        if not todo:
            continue
        model = get_model(name).cuda().eval()
        pr = OccupancyProbe(model.out_dim + model.query_dim, 128).cuda()
        pr.load_state_dict(torch.load(ROOT / "results" / "performance" / name / "probe_R.pt", map_location="cuda"))
        pr.eval()
        for vid in todo:
            rm = Room(PACKS / vid, "cuda", model.token_cache)
            n_occ = len(rm.occ)
            for k in KS:
                S = np.arange(k)
                cs, cf = rm.observed_counts(S)
                r = predict(rm, model, pr, S)
                res[vid][str(k)][key] = scores(r["P"], cs > 0, cf > 0, n_occ)
                del r
            OUT.write_text(json.dumps(res))
            print(f"  {key} {vid} k=10 f1 {res[vid]['10'][key]['f1']:.2f}", flush=True)
            del rm
            torch.cuda.empty_cache()
        del model


if __name__ == "__main__":
    if "--pipeline" in sys.argv:
        add_pipeline()
    else:
        main()
