"""Two-stream model + depth estimated by the model itself: geometry distilled into the representation.

Builds on models/two_stream.py (seen maps + scene memory queried at any 3D point) and adds:

  DEPTH HEAD     every patch of every view -> distribution over 32 depth bins (utils/depth.py BINS),
                 from the patch's DINOv2 token + its context in the scene memory. Trained against sensor
                 depth with KL divergence on TRAIN rooms only; at test time depth comes from images alone.
  GEOMETRY AT x  for every view that sees x, compare x's distance z with the predicted depth d of that ray:
                   surface  P(d ~ z)      free  P(d > z): the ray passes x       hidden  P(d < z): x is behind
                 summed over views -> geo(x) = [surface, free, hidden evidence, surface share]
  UNSEEN STREAM  the memory query predicts geometry where the views give little or none
  OCCUPANCY      logit(x) = MLP(geo(x), view count, memory code at x)  (fusion of seen geometry + prediction)

query(x) -> [fused 384-d feature, geo(x) (4), occupancy logit (1)]  (read by the fixed probe in eval/probe.py)

Training (eval/train_geo.py), student = 1..20 views, teacher = EMA copy on 100 views:
  depth KL (sensor depth of the student's views)  +  geometry KL: student occupancy at x vs. the teacher's
  occupancy from ITS OWN estimated depth over 100 views  +  BYOL feature alignment  +  keep loss.
"""
from __future__ import annotations


import torch
import torch.nn as nn
import torch.nn.functional as F

from models.two_stream import DinoV2TwoStream
from utils.depth import BINS, carve
from utils.rays import patch_rays
from utils.room import Views
from utils.sampling import sample_maps

GEO_DIM = 4



def _default_ckpt(name: str):
    """checkpoints/<name>/model.pt, else the older results/training/<name>/model.pt."""
    from utils.paths import CHECKPOINTS, RESULTS
    p = CHECKPOINTS / name / "model.pt"
    return p if p.exists() else RESULTS / "training" / name / "model.pt"


class DinoV2GeoStream(DinoV2TwoStream):
    name = "dinov2_geostream"
    label = "DINOv2 two-stream + estimated depth (distilled)"

    def __init__(self, variant: str = "vits14", width: int = 256, ckpt: str | None = "default", **kw):
        super().__init__(variant=variant, width=width, ckpt=None, **kw)
        nb = len(BINS)
        self.register_buffer("log_bins", torch.tensor(BINS).log())
        self.dhead = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, nb))
        self.occ = nn.Sequential(nn.Linear(GEO_DIM + 1 + width, width), nn.GELU(), nn.Linear(width, 1))
        self.query_dim = self.out_dim + GEO_DIM + 1
        self._load(ckpt)

    def _load(self, ckpt):
        from pathlib import Path
        from utils.paths import RESULTS  # noqa: F401
        path = _default_ckpt(self.name) if ckpt == "default" else (Path(ckpt) if ckpt else None)
        if path is not None and path.exists():
            self.load_state_dict(torch.load(path, map_location="cpu")["model"])
            self.trained = True
            print(f"[{self.name}] loaded weights {path}")
        elif ckpt:
            print(f"[{self.name}] WARNING no weights at {path}: untrained")

    # ------------------------------------------------------------------ scene (batched)
    def scene(self, tokens, R, C, intr, mask):
        """-> update (B,K,D,Gh,Gw), memory L (B,M,w), centre (B,3), depth logits (B,K,NB,Gh,Gw)."""
        B, K, D, Gh, Gw = tokens.shape
        G = Gh * Gw
        dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else torch.float32
        x = tokens.to(dt).permute(0, 1, 3, 4, 2).reshape(B, K * G, D)
        m = mask.float()
        center = (C * m[..., None]).sum(1) / m.sum(1, keepdim=True)
        rays = patch_rays(R, C, intr, (Gh, Gw), center[:, None]).reshape(B, K * G, 9)
        tmask = mask[:, :, None].expand(B, K, G).reshape(B, K * G)
        h = self.inp(x) + self.ray(rays)
        L = self.read(self.latents.expand(B, -1, -1), h, tmask)
        for blk in self.think:
            L = blk(L)
        wo = self.write(self.nw(h), self.nl(L))
        upd = self.out(wo).view(B, K, Gh, Gw, D).permute(0, 1, 4, 2, 3)
        dl = self.dhead(torch.cat([h, wo], -1)).view(B, K, Gh, Gw, -1).permute(0, 1, 4, 2, 3)
        return upd, L, center, dl

    # ------------------------------------------------------------------ points (one room)
    def geometry(self, dprob, views: Views, X):
        """dprob (k, NB, Gh, Gw) depth distributions -> geo (N, 4), view count n (N, 1), S, F (utils/depth.carve)."""
        return carve(dprob, views, X, self.log_bins)

    def point_all(self, maps, dprob, views: Views, L, center, X, chunk: int = 8192) -> dict:
        """Everything the model says about points X: fused feature, geometry, occupancy logit, evidence."""
        outs = {k: [] for k in ("feat", "geo", "logit", "S", "Fr", "n")}
        for s in range(0, len(X), chunk):
            x = X[s:s + chunk]
            feat, valid, _ = sample_maps(maps, views, x)
            mv = valid[..., None].float()
            n = mv.sum(0)
            seen = (feat * mv).sum(0) / n.clamp(min=1)
            u, q = self.unseen(L, center, x)
            g = torch.sigmoid(self.gate(torch.cat([q, torch.log1p(n).to(q.dtype)], -1)))
            geo, _, S, Fr = self.geometry(dprob, views, x)
            logit = self.occ(torch.cat([geo.to(q.dtype), torch.log1p(n).to(q.dtype), q], -1))[:, 0]
            for key, val in (("feat", seen + g * u), ("geo", geo), ("logit", logit), ("S", S), ("Fr", Fr), ("n", n)):
                outs[key].append(val)
        return {k: torch.cat(v) for k, v in outs.items()}

    def forward(self, views: Views) -> dict:
        mask = torch.ones(1, views.k, dtype=torch.bool, device=views.tokens.device)
        upd, L, center, dl = self.scene(views.tokens[None], views.R[None], views.C[None], views.intr[None], mask)
        maps = views.tokens.float() + upd[0].float()
        dprob = F.softmax(dl[0].float(), dim=1)

        def query(X):
            o = self.point_all(maps, dprob, views, L[0], center[0], X)
            return torch.cat([o["feat"].float(), o["geo"].float(), o["logit"].float()[:, None]], -1)
        return {"maps": maps, "query": query, "depth": dprob}
