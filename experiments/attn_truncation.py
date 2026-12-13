"""How much attention does the 3D-cell neighbourhood drop?  (trained dinov2_depth_fuse, 20 test rooms)

For the first k pool frames of each test room we run the trained model and, inside each GeoPriorAttention block,
also compute the FULL attention of every patch over all patches of the other views (same q, k, beta, log P).
Reported per room (then mean / std over rooms):
  kept      attention mass that falls on the cell neighbours actually used (2 grids x m = 16), averaged over
            patches and heads; 1 - kept = what truncation throws away
  kept_rand same, for a random set of the same size (what the mass would be without the geometric choice)
  n_nb      mean number of distinct neighbours per patch;  empty = share of patches with none
  sigma     median depth spread sigma_i (m);  beta per head of each block

  python experiments/attn_truncation.py  ->  results/fair_eval/attn_truncation.json
"""
from __future__ import annotations

import json
import math
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import models.depth_fuse as DF  # noqa: E402
from fair_eval import room_list  # noqa: E402
from models import get_model  # noqa: E402
from utils.gpu import limit_gpu  # noqa: E402
from utils.room import Room  # noqa: E402

PACKS = ROOT / "data" / "processed" / "packs"
OUT = ROOT / "results" / "fair_eval" / "attn_truncation.json"
REC: list[dict] = []
_orig_forward = DF.GeoPriorAttention.forward
_orig_mix = DF.DinoV2DepthFuse.mix
CTX = {}


def mix_hook(self, s, pts, sig, view, k):
    CTX["view"] = view
    return _orig_mix(self, s, pts, sig, view, k)


def forward_hook(self, s, p, sig, nb):
    N, w = s.shape
    h, dh = self.h, w // self.h
    x = self.norm(s)
    Q, K = self.q(x).view(N, h, dh).float(), self.k(x).view(N, h, dh).float()
    view = CTX["view"]
    g = torch.Generator(device=s.device).manual_seed(0)
    kept, kept_r, cnts = [], [], []
    for i in range(0, N, 1024):
        q, pq, sq = Q[i:i + 1024], p[i:i + 1024].float(), sig[i:i + 1024].float()
        n = len(q)
        sim = torch.einsum("nhd,jhd->nhj", q, K) / math.sqrt(dh)
        var = sq[:, None] ** 2 + sig.float()[None] ** 2 + self.c ** 2
        logp = -torch.cdist(pq, p.float()) ** 2 / (2 * var) - 0.5 * var.log()
        logit = sim + self.beta.float()[None, :, None] * logp[:, None]
        other = view[i:i + n, None] != view[None]
        logit = logit.masked_fill(~other[:, None], float("-inf"))
        a = torch.softmax(logit, -1)                                            # full attention (n, h, N)
        sel = torch.zeros(n, N, dtype=torch.bool, device=s.device)
        nbi = nb[i:i + n]
        rows = torch.arange(n, device=s.device)[:, None].expand_as(nbi)
        sel[rows[nbi >= 0], nbi[nbi >= 0]] = True
        cnt = sel.sum(1)
        kept.append((a * sel[:, None]).sum(-1).mean(1))
        # random set of the same size among other-view patches
        r = torch.rand(n, N, generator=g, device=s.device).masked_fill(~other, 2.0)
        rk = r.argsort(1)
        rs = torch.zeros_like(sel)
        ar = torch.arange(N, device=s.device)[None].expand(n, N)
        rs.scatter_(1, rk, ar < cnt[:, None])
        kept_r.append((a * rs[:, None]).sum(-1).mean(1))
        cnts.append(cnt.float())
    REC.append(dict(kept=torch.cat(kept), kept_r=torch.cat(kept_r),
                    n_nb=torch.cat(cnts),
                    sig=sig.float()))
    return _orig_forward(self, s, p, sig, nb)


@torch.no_grad()
def main(k: int = 10):
    warnings.filterwarnings("ignore")
    limit_gpu(0.5)
    DF.GeoPriorAttention.forward = forward_hook
    DF.DinoV2DepthFuse.mix = mix_hook
    model = get_model("dinov2_depth_fuse").cuda().eval()
    res = {"beta": [blk.beta.tolist() for blk in model.cross], "k": k, "rooms": {}}
    for vid in room_list("test"):
        REC.clear()
        rm = Room(PACKS / vid, "cuda", model.token_cache)
        model(rm.views(np.arange(k)))
        sel = [r for r in REC]
        res["rooms"][vid] = {f"b{b}_{m}": float(sel[b][m].mean()) for b in range(len(sel))
                             for m in ("kept", "kept_r")}
        n_nb = sel[0]["n_nb"]
        res["rooms"][vid] |= dict(n_nb=float(n_nb.mean()), empty=float((n_nb == 0).float().mean()),
                                  sigma=float(sel[0]["sig"].median()))
        print(vid, {a: round(b, 3) for a, b in res["rooms"][vid].items()}, flush=True)
        del rm
    R = res["rooms"]
    res["summary"] = {m: (float(np.mean([r[m] for r in R.values()])), float(np.std([r[m] for r in R.values()], ddof=1)))
                      for m in next(iter(R.values()))}
    print("summary", res["summary"])
    OUT.with_name(f"attn_truncation_k{k}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10)
