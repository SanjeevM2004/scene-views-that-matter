"""Where should the ARCHITECTURE (not the pipeline) matter? Same pipeline, same probe recipe; only the mixer differs.
  A  more views than training (trained with k <= 20): first k frames, k = 10, 20, 40, 70, 100 (rooms whose pool
     has >= k frames). Global attention spreads over k*G tokens; ours only compares patches in the same 3D cell.
  B  pose noise at k = 10: the MODEL gets perturbed poses (centre ~ N(0, s_t^2) per axis, rotation by a random axis,
     angle ~ N(0, s_r^2)); the probe reads with the clean poses, so only the scene model is stressed. Same noise
     for every model (seeded per room).
Score = F1 / fill / precision on the surface no given frame saw (as experiments/frames_curve.py).

  python experiments/arch_stress.py   ->  results/fair_eval/arch_stress.json (resumable per model and room)
"""
from __future__ import annotations

import json
import math
import sys
import warnings
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from eval.probe import OccupancyProbe  # noqa: E402
from models import get_model  # noqa: E402
from utils.gpu import limit_gpu  # noqa: E402
from utils.room import Room  # noqa: E402
from utils.scene_viz import predict  # noqa: E402

PACKS = ROOT / "data" / "processed" / "packs"
PERF = ROOT / "results" / "performance"
OUT = ROOT / "results" / "fair_eval" / "arch_stress.json"
MODELS = {"ours": "dinov2_depth_fuse", "mix_vggt": "dinov2_mix_vggt", "mix_cut3r": "dinov2_mix_cut3r",
          "mix_point3r": "dinov2_mix_point3r", "control": None}
KS_A = (10, 20, 40, 70, 100)
NOISE = ((0.0, 0.0), (0.05, 1.0), (0.10, 2.0), (0.20, 4.0))     # (metres, degrees)
K_B = 10


def test_rooms():
    split = json.loads((ROOT / "results" / "fair_eval" / "rooms.json").read_text()) \
        if (ROOT / "results" / "fair_eval" / "rooms.json").exists() else None
    if split:
        return split["test"]
    from fair_eval import room_list
    return room_list("test")


def scores(r, n_occ):
    """Hidden surface = scanned voxels in X no given frame saw + scanned surface NO pool frame saw (room._extra_X;
    without it the target is empty once k = pool size). Hidden empty space = free voxels no given frame saw."""
    P, PE = r["P"], r["PE"]
    po, pf = P[:n_occ], P[n_occ:]
    hid, hidf = ~r["seen"], ~r["seen_free"]
    tp = (po & hid).sum() + PE.sum()
    fp = (pf & hidf).sum()
    n_hid = hid.sum() + len(PE)
    rec = tp / max(n_hid, 1)
    prec = tp / max(tp + fp, 1)
    return dict(fill=float(rec), prec=float(prec), f1=float(2 * prec * rec / max(prec + rec, 1e-9)),
                n_hid=int(n_hid), n_hid_free=int(hidf.sum()))


def rot(axis, ang):
    a = axis / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def noisy(views, st, sr, seed):
    g = np.random.default_rng(seed)
    k = views.k
    dR = np.stack([rot(g.normal(size=3), math.radians(sr) * g.normal()) for _ in range(k)])
    dC = st * g.normal(size=(k, 3))
    t = lambda a: torch.as_tensor(a, dtype=views.R.dtype, device=views.R.device)
    return replace(views, R=t(dR) @ views.R, C=views.C + t(dC))


@torch.no_grad()
def main():
    warnings.filterwarnings("ignore")
    limit_gpu(0.15)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    rooms = test_rooms()
    for key, name in MODELS.items():
        R = res.setdefault(key, {})
        todo = [v for v in rooms if v not in R]
        if not todo:
            continue
        model = get_model(name).cuda().eval() if name else None
        run = PERF / (name or "dinov2_depth_fuse")
        pr = OccupancyProbe((model.out_dim + model.query_dim) if model else 0, 128).cuda()
        pr.load_state_dict(torch.load(run / f"probe_{'R' if model else 'B'}.pt", map_location="cuda"))
        pr.eval()
        for vid in todo:
            rm = Room(PACKS / vid, "cuda", model.token_cache if model else None)
            n_occ, pool = len(rm.occ), len(rm.R)
            out = {"A": {}, "B": {}}
            for k in KS_A:
                if k > pool:
                    continue
                S = np.arange(k)
                r = predict(rm, model, pr, S)
                out["A"][str(k)] = scores(r, n_occ)
                del r
                torch.cuda.empty_cache()
            if model is not None:
                S = np.arange(K_B)
                for st, sr in NOISE:
                    rep = model(noisy(rm.views(S), st, sr, int(vid) % 100003))
                    r = predict(rm, model, pr, S, rep=rep)
                    out["B"][f"{st}_{sr}"] = scores(r, n_occ)
                    del r, rep
            R[vid] = out
            OUT.write_text(json.dumps(res))
            print(f"  {key:12s} {vid} ({len(R)}/{len(rooms)}) " +
                  " ".join(f"k{k}:{v['f1']:.3f}" for k, v in out["A"].items()) + "  noise: " +
                  " ".join(f"{v['f1']:.3f}" for v in out["B"].values()), flush=True)
            del rm
            torch.cuda.empty_cache()
        del model


if __name__ == "__main__":
    main()
