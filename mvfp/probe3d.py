"""Novel-view depth probe for experiment 1b (SRT-style ray queries).

Pieces taken from SRT (Sajjadi et al., CVPR 2022) and its reference implementation:
  * rays expressed in the frame of a reference context camera (SRT: the first input camera),
  * Fourier ray encoding, 15 octaves for origin (starting at 2^-5) and direction (starting at 2^0),
  * learned camera-id embedding: reference camera vs the others,
  * decoder = queries (target rays) that only cross-attend to the scene tokens, 2 layers.
The probe is identical for every row; only the context tokens change:
  raw   : DINOv2 cell feature + ray embedding of that cell, for K context views
  rays  : ray embedding only (where the context cameras look, no image content)
  later : SRT set-latent tokens z (step 4)
Output: log depth per target cell.
"""
import math

import torch
from torch import nn

from .model import CrossAttnBlock

RAY_DIM = 2 * (3 + 3 * 2 * 15)        # origin + direction, each raw xyz + 15 sin/cos octaves


def fourier(x: torch.Tensor, start: int, n: int) -> torch.Tensor:
    freqs = (2.0 ** torch.arange(start, start + n, device=x.device, dtype=x.dtype)) * math.pi
    xf = x[..., None] * freqs                                        # [..., 3, n]
    return torch.cat([x, torch.sin(xf).flatten(-2), torch.cos(xf).flatten(-2)], -1)


def ray_embed(rays: torch.Tensor) -> torch.Tensor:
    """[..., 6] (origin, direction) -> [..., RAY_DIM]."""
    return torch.cat([fourier(rays[..., :3], -5, 15), fourier(rays[..., 3:], 0, 15)], -1)


def to_reference(rays: torch.Tensor, T_ref: torch.Tensor) -> torch.Tensor:
    """World rays [B, ..., 6] -> rays in the reference camera frame. T_ref [B, 4, 4] camera-to-world."""
    R, t = T_ref[:, :3, :3], T_ref[:, :3, 3]
    shape = rays.shape
    r = rays.reshape(shape[0], -1, 6)
    o = torch.einsum("bij,bni->bnj", R, r[..., :3] - t[:, None])     # R^T (o - t)
    d = torch.einsum("bij,bni->bnj", R, r[..., 3:])
    return torch.cat([o, d], -1).reshape(shape)


class RayDepthProbe(nn.Module):
    def __init__(self, feat_dim: int = 768, d: int = 256, heads: int = 8, layers: int = 2,
                 use_feats: bool = True):
        super().__init__()
        self.use_feats = use_feats
        if use_feats:
            self.feat = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, d))
        self.ray_tok = nn.Linear(RAY_DIM, d)
        self.cam = nn.Embedding(2, d)                                # 0 = reference camera, 1 = others
        self.ray_q = nn.Sequential(nn.Linear(RAY_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([CrossAttnBlock(d, heads) for _ in range(layers)])
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

    def forward(self, ctx_rays, tgt_rays, ctx_feats=None, ref_pose=None):
        """ctx_rays [B,K,P,6], tgt_rays [B,T,Q,6] in world; ctx_feats [B,K,P,F]; ref_pose [B,4,4].
        Returns log depth [B,T,Q]."""
        B, K, P, _ = ctx_rays.shape
        T, Q = tgt_rays.shape[1:3]
        cr, tr = to_reference(ctx_rays, ref_pose), to_reference(tgt_rays, ref_pose)
        tok = self.ray_tok(ray_embed(cr))                            # [B,K,P,d]
        cam_id = torch.ones(K, dtype=torch.long, device=tok.device)
        cam_id[0] = 0
        tok = tok + self.cam(cam_id)[None, :, None]
        if self.use_feats:
            tok = tok + self.feat(ctx_feats.float())
        q = self.ray_q(ray_embed(tr)).reshape(B, T * Q, -1)
        mem = tok.reshape(B, K * P, -1)
        for blk in self.blocks:
            q = blk(q, mem)
        return self.head(q).reshape(B, T, Q)
