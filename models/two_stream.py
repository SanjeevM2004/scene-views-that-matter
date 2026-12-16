"""Two-stream scene model on frozen DINOv2: one embedding READS what is seen, one PREDICTS what is not.

  views (k frames: DINOv2 tokens + cameras)
    |
    +-- SEEN stream    per-view maps = tokens + small update (zero-initialised, kept small by the keep loss)
    |                  -> read at a 3D point x by projecting x into the views that see it
    |
    +-- SCENE MEMORY   128 latents cross-attend to every patch of every view (+ its camera ray), then
    |                  self-attend: a compact summary of the room built from the k views only
    |
    +-- UNSEEN stream  query(x): x (relative to the mean camera) -> Fourier code -> attends to the memory
                       -> a predicted DINOv2-like feature at x, even if no view covers x
  FUSION   f(x) = seen(x) + g(x) * unseen(x),  g = sigmoid(MLP(view count at x, unseen code))
           where views see x the seen stream dominates; where none do, f(x) = g * unseen(x)

Training (old BYOL trainer, now superseded by eval/train_geo.py; kept as the base of models/geo_stream.py): student = this model on 1..20 views, teacher = EMA copy on
all 100 views; at random 3D points on the teacher's camera rays the student's f(x) must predict the
teacher's f(x). Points the student's views do not cover = "not in the k views, but in the 100 views".

Evaluation: forward() returns {"maps": seen maps, "query": f}; the fixed readout appends f(x) to the map
readout (eval/probe.py). Weights: results/training/<name>/model.pt (loaded automatically if present).
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn

from models.dinov2 import DinoV2
from models.fusion import Attention, Block
from utils.paths import RESULTS
from utils.rays import patch_rays
from utils.room import Views
from utils.sampling import sample_maps

FREQS = (0.25, 0.5, 1, 2, 4, 8)   # cycles per metre for the point code


def point_code(x: torch.Tensor) -> torch.Tensor:
    """(N, 3) metres -> (N, 3 + 6*len(FREQS)) Fourier code."""
    a = x[..., None] * (torch.tensor(FREQS, device=x.device) * 2 * math.pi)       # (N, 3, F)
    return torch.cat([x, a.sin().flatten(-2), a.cos().flatten(-2)], -1)



def _default_ckpt(name: str):
    """checkpoints/<name>/model.pt, else the older results/training/<name>/model.pt."""
    from utils.paths import CHECKPOINTS
    p = CHECKPOINTS / name / "model.pt"
    return p if p.exists() else RESULTS / "training" / name / "model.pt"


class DinoV2TwoStream(DinoV2):
    name = "dinov2_twostream"
    label = "DINOv2 two-stream (seen + predicted unseen, BYOL)"

    def __init__(self, variant: str = "vits14", width: int = 256, latents: int = 128, heads: int = 8,
                 depth: int = 3, ckpt: str | None = "default"):
        super().__init__(variant)
        D = self.out_dim
        self.query_dim = D
        self.inp = nn.Linear(D, width)
        self.ray = nn.Sequential(nn.Linear(9, width), nn.GELU(), nn.Linear(width, width))
        self.latents = nn.Parameter(torch.randn(latents, width) * 0.02)
        self.read = Block(width, heads)
        self.think = nn.ModuleList(Block(width, heads) for _ in range(depth))
        # seen stream: small update written back into every patch
        self.nw, self.nl = nn.LayerNorm(width), nn.LayerNorm(width)
        self.write = Attention(width, heads)
        self.out = nn.Linear(width, D)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        # unseen stream: point query into the memory
        self.qin = nn.Sequential(nn.Linear(3 + 6 * len(FREQS), width), nn.GELU(), nn.Linear(width, width))
        self.qblocks = nn.ModuleList(Block(width, heads) for _ in range(2))
        self.qout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, D))
        # fusion gate
        self.gate = nn.Sequential(nn.Linear(width + 1, width), nn.GELU(), nn.Linear(width, 1))
        self.trained = False
        path = _default_ckpt(self.name) if ckpt == "default" else (Path(ckpt) if ckpt else None)
        if path is not None and path.exists():
            self.load_state_dict(torch.load(path, map_location="cpu")["model"])
            self.trained = True
            print(f"[{self.name}] loaded weights {path}")
        elif ckpt:
            print(f"[{self.name}] WARNING no weights at {path}: untrained")

    # ------------------------------------------------------------------ scene (batched over rooms)
    def scene(self, tokens, R, C, intr, mask):
        """tokens (B, K, D, Gh, Gw), cameras (B, K, ...), mask (B, K) ->
        update (B, K, D, Gh, Gw) for the seen maps, memory L (B, M, w), centre (B, 3)."""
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
        upd = self.out(self.write(self.nw(h), self.nl(L)))
        return upd.view(B, K, Gh, Gw, D).permute(0, 1, 4, 2, 3), L, center

    # ------------------------------------------------------------------ points (one room)
    def unseen(self, L, center, X):
        """L (M, w), center (3,), X (N, 3) -> unseen feature (N, D), query code (N, w)."""
        q = self.qin(point_code(X - center))[None]
        for blk in self.qblocks:
            q = blk(q, L[None])
        q = q[0]
        return self.qout(q), q

    def fused(self, maps, views: Views, L, center, X, chunk: int = 8192):
        """f(x) = seen(x) + g * unseen(x) for points X (N, 3) -> (N, D); also returns seen mean and count."""
        outs, seens, counts = [], [], []
        for s in range(0, len(X), chunk):
            x = X[s:s + chunk]
            feat, valid, _ = sample_maps(maps, views, x)
            mv = valid[..., None].float()
            n = mv.sum(0)
            seen = (feat * mv).sum(0) / n.clamp(min=1)
            u, q = self.unseen(L, center, x)
            g = torch.sigmoid(self.gate(torch.cat([q, torch.log1p(n).to(q.dtype)], -1)))
            outs.append(seen + g * u)
            seens.append(seen)
            counts.append(n)
        return torch.cat(outs), torch.cat(seens), torch.cat(counts)

    def forward(self, views: Views) -> dict:
        mask = torch.ones(1, views.k, dtype=torch.bool, device=views.tokens.device)
        upd, L, center = self.scene(views.tokens[None], views.R[None], views.C[None], views.intr[None], mask)
        maps = views.tokens.float() + upd[0].float()
        return {"maps": maps, "query": lambda X: self.fused(maps, views, L[0], center[0], X)[0]}
