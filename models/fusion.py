"""DINOv2 + a small TRAINED view-fusion module (the first trained model).

Frozen DINOv2 tokens of k views go in; one map per view comes out (same shape as the tokens), so it is
evaluated exactly like every other model. Inputs: tokens + camera poses/intrinsics only.

  tokens (B, k, 384, 14, 18) + patch rays (utils/rays.py)
     -> h = Linear(token) + MLP(ray)                     every patch of every view, width 256
     -> READ    64 learned "room memory" latents cross-attend to all k*252 patches
     -> THINK   2 self-attention blocks over the latents
     -> WRITE   every patch cross-attends to the latents -> update
     -> map = token + Linear(update)                                 Linear is zero-initialised:
                                                                     untrained model == plain DINOv2
  room embedding z = MLP(mean of the output maps), L2-normalised     (used only by the training loss)
                     dinov2_fusion_nohead: z = mean of the output maps, no MLP

Training (early experiment, trainer removed; this file is kept for the shared Attention / Block layers):
  InfoNCE   z(few views of room r) <-> z(all 100 views of room r) positive; other rooms negative
  keep      the 100-view maps must stay close to the original DINOv2 tokens (relative squared change)

Weights: results/training/<name>/model.pt (loaded automatically if present).
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.dinov2 import DinoV2
from utils.paths import RESULTS
from utils.rays import patch_rays
from utils.room import Views



def _default_ckpt(name: str):
    """checkpoints/<name>/model.pt, else the older results/training/<name>/model.pt."""
    from utils.paths import CHECKPOINTS
    p = CHECKPOINTS / name / "model.pt"
    return p if p.exists() else RESULTS / "training" / name / "model.pt"


class Attention(nn.Module):
    def __init__(self, w: int, heads: int):
        super().__init__()
        self.h = heads
        self.q, self.kv, self.o = nn.Linear(w, w), nn.Linear(w, 2 * w), nn.Linear(w, w)

    def forward(self, q, kv, mask=None):
        """q (B, Nq, w), kv (B, Nk, w), mask (B, Nk) True = attend."""
        B, Nq, w = q.shape
        Nk, h = kv.shape[1], self.h
        Q = self.q(q).view(B, Nq, h, w // h).transpose(1, 2)
        K, V = self.kv(kv).view(B, Nk, 2, h, w // h).permute(2, 0, 3, 1, 4)
        am = None if mask is None else mask[:, None, None, :]
        o = F.scaled_dot_product_attention(Q, K, V, attn_mask=am)
        return self.o(o.transpose(1, 2).reshape(B, Nq, w))


class Block(nn.Module):
    """Pre-norm transformer block: q attends to kv (kv = q for self-attention), then an MLP."""

    def __init__(self, w: int, heads: int):
        super().__init__()
        self.nq, self.nkv, self.n2 = nn.LayerNorm(w), nn.LayerNorm(w), nn.LayerNorm(w)
        self.attn = Attention(w, heads)
        self.mlp = nn.Sequential(nn.Linear(w, 4 * w), nn.GELU(), nn.Linear(4 * w, w))

    def forward(self, q, kv=None, mask=None):
        kv = q if kv is None else kv
        q = q + self.attn(self.nq(q), self.nkv(kv), mask)
        return q + self.mlp(self.n2(q))


class DinoV2Fusion(DinoV2):
    name = "dinov2_fusion"
    label = "DINOv2 + trained view fusion"
    use_head = True          # trainable projection head for the room embedding z

    def __init__(self, variant: str = "vits14", width: int = 256, latents: int = 64, heads: int = 8,
                 depth: int = 2, emb_dim: int = 128, ckpt: str | None = "default"):
        super().__init__(variant)
        D = self.out_dim
        self.inp = nn.Linear(D, width)          # DINOv2 tokens are already layer-normalised
        self.ray = nn.Sequential(nn.Linear(9, width), nn.GELU(), nn.Linear(width, width))
        self.latents = nn.Parameter(torch.randn(latents, width) * 0.02)
        self.read = Block(width, heads)
        self.think = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.nw, self.nl = nn.LayerNorm(width), nn.LayerNorm(width)
        self.write = Attention(width, heads)
        self.out = nn.Linear(width, D)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.head = nn.Sequential(nn.Linear(D, 512), nn.GELU(), nn.Linear(512, emb_dim)) if self.use_head             else nn.Identity()
        self.trained = False
        path = _default_ckpt(self.name) if ckpt == "default" else (Path(ckpt) if ckpt else None)
        if path is not None and path.exists():
            self.load_state_dict(torch.load(path, map_location="cpu")["model"])
            self.trained = True
            print(f"[{self.name}] loaded weights {path}")
        elif ckpt:
            print(f"[{self.name}] WARNING no weights at {path}: untrained = identical to plain DINOv2")

    def fuse(self, tokens, R, C, intr, mask):
        """Batched: tokens (B, K, D, Gh, Gw), R (B, K, 3, 3), C (B, K, 3), intr (B, K, 4), mask (B, K)
        -> update (B, K, D, Gh, Gw) with maps = tokens + update, and room embedding z (B, emb_dim).
        (Returning the update, not the maps, saves a full-size float32 copy during training.)"""
        B, K, D, Gh, Gw = tokens.shape
        G = Gh * Gw
        dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else torch.float32
        x = tokens.to(dt).permute(0, 1, 3, 4, 2).reshape(B, K * G, D)
        m = mask.float()
        center = (C * m[..., None]).sum(1) / m.sum(1, keepdim=True)                  # (B, 3) mean camera
        rays = patch_rays(R, C, intr, (Gh, Gw), center[:, None]).reshape(B, K * G, 9)
        tmask = mask[:, :, None].expand(B, K, G).reshape(B, K * G)
        h = self.inp(x) + self.ray(rays)
        L = self.read(self.latents.expand(B, -1, -1), h, tmask)
        for blk in self.think:
            L = blk(L)
        upd = self.out(self.write(self.nw(h), self.nl(L)))                           # (B, K*G, D)
        tm = tmask[..., None].to(upd.dtype)
        pooled = ((x * tm).sum(1, dtype=torch.float32) + (upd * tm).sum(1, dtype=torch.float32))             / tmask.sum(1, keepdim=True)                                             # mean of the output maps
        z = F.normalize(self.head(pooled), dim=-1)
        return upd.view(B, K, Gh, Gw, D).permute(0, 1, 4, 2, 3), z

    def forward(self, views: Views) -> torch.Tensor:
        mask = torch.ones(1, views.k, dtype=torch.bool, device=views.tokens.device)
        upd, _ = self.fuse(views.tokens[None], views.R[None], views.C[None], views.intr[None], mask)
        return views.tokens.float() + upd[0].float()



class DinoV2FusionNoHead(DinoV2Fusion):
    """Same model, but z = normalise(mean of the output maps) with NO trainable head, so the contrastive loss
    can only be lowered by changing the maps themselves (v1's head solved InfoNCE alone; maps moved 0.05%)."""
    name = "dinov2_fusion_nohead"
    label = "DINOv2 + trained view fusion (no head)"
    use_head = False
