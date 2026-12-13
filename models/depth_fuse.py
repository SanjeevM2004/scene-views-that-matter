"""Depth-AE model with ORTHOGONAL image and geometry streams: images are merged across views by their own
correlation, and geometry (the distilled depth) only says whether two patches can be the same 3D place.

  image stream     s = W_s DINOv2 token + ray code                  (semantics)
  geometry stream  z0 = distilled depth embedding (frozen-teacher space), d0 = E[depth] via the frozen
                   teacher decoder, p = camera + d0 * ray (3D point), sigma = d0 * std(log depth)
  CROSS-VIEW GEOMETRY-PRIOR ATTENTION (image values, image similarity, geometric prior):
      logit(i, j) = (W_q s_i) . (W_k s_j) / sqrt(d)  +  beta * log P(i, j same place)
      log P = -|p_i - p_j|^2 / (2 (sigma_i^2 + sigma_j^2 + c^2)) - 1/2 log(sigma_i^2 + sigma_j^2 + c^2)
      s_i <- s_i + W_o sum_j softmax_j(logit) W_v s_j        over patches j of OTHER views
  Linear in k: j is restricted to patches whose 3D points share a 30 cm cell with p_i (two grids shifted by
  half a cell, at most m patches per cell), so the cost is O(k * G * m) instead of VGGT's O((k * G)^2).
  Then: memory read of [s ; g] (g = geometry code), write-back, refined depth embedding, seen maps,
  depth-weighted reading, memory query for unseen space (as models/depth_ae.py).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.depth_ae import DinoV2DepthAE
from models.two_stream import point_code
from utils.rays import patch_rays


def cell_neighbours(p: torch.Tensor, view: torch.Tensor, cell: float = 0.3, m: int = 16,
                    generator=None) -> torch.Tensor:
    """p (N, 3) points, view (N,) view id -> (N, 2m) indices of up to m other-view points in the same cell,
    for two grids shifted by half a cell; -1 = empty."""
    N = len(p)
    out = []
    for shift in (0.0, 0.5):
        c = torch.floor(p / cell + shift).long().clamp(-1000, 1000) + 1000
        key = (c[:, 0] * 2001 + c[:, 1]) * 2001 + c[:, 2]
        perm = torch.randperm(N, device=p.device, generator=generator)             # random m per crowded cell
        uniq, inv = torch.unique(key[perm], return_inverse=True)
        order = torch.argsort(inv, stable=True)
        inv_s = inv[order]
        counts = torch.bincount(inv_s, minlength=len(uniq))
        start = torch.cumsum(counts, 0) - counts
        rank = torch.arange(N, device=p.device) - start[inv_s]
        table = torch.full((len(uniq), m), -1, dtype=torch.long, device=p.device)
        keep = rank < m
        table[inv_s[keep], rank[keep]] = perm[order[keep]]
        cell_of = torch.empty(N, dtype=torch.long, device=p.device)
        cell_of[perm] = inv
        nb = table[cell_of]                                                          # (N, m)
        same = (nb >= 0) & (view[nb.clamp(min=0)] == view[:, None])                  # drop same-view patches
        out.append(nb.masked_fill(same, -1))
    return torch.cat(out, 1)


class GeoPriorAttention(nn.Module):
    def __init__(self, w: int, heads: int = 8, c: float = 0.05):
        super().__init__()
        self.h, self.c = heads, c
        self.norm = nn.LayerNorm(w)
        self.q, self.k, self.v, self.o = (nn.Linear(w, w) for _ in range(4))
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.o.bias)
        self.beta = nn.Parameter(torch.ones(heads))
        self.mlp = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, 2 * w), nn.GELU(), nn.Linear(2 * w, w))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, s, p, sig, nb):
        """s (N, w), p (N, 3), sig (N,), nb (N, M) neighbour indices (-1 = none) -> updated s."""
        N, w = s.shape
        h, dh = self.h, w // self.h
        x = self.norm(s)
        Q = self.q(x).view(N, h, dh)
        K, V = self.k(x).view(N, h, dh), self.v(x).view(N, h, dh)
        M = nb.shape[1]
        chunk = 4096                       # patches per block: same numbers, bounded memory for k up to 100 views
        upd = torch.cat([self._attend(Q[i:i + chunk], K, V, p[i:i + chunk], p, sig[i:i + chunk], sig,
                                      nb[i:i + chunk], M, dh) for i in range(0, N, chunk)]).reshape(N, w)
        s = s + self.o(upd)
        return s + self.mlp(s)

    def _attend(self, Q, K, V, pq, p, sq, sig, nb, M, dh):
        n = len(Q)
        ok = nb >= 0
        jf = nb.clamp(min=0).reshape(-1)
        take = lambda t: t.index_select(0, jf).view(n, M, *t.shape[1:])   # backward = fast index_add
        sim = torch.einsum("nhd,nmhd->nhm", Q, take(K)) / math.sqrt(dh)              # image correlation
        var = (sq[:, None] ** 2 + take(sig) ** 2 + self.c ** 2).float()
        logp = -((pq[:, None] - take(p)) ** 2).sum(-1).float() / (2 * var) - 0.5 * var.log()   # P(same place)
        logit = sim.float() + self.beta[None, :, None] * logp[:, None]
        logit = logit.masked_fill(~ok[:, None], float("-inf"))
        has = ok.any(1)
        a = torch.softmax(logit.masked_fill(~has[:, None, None], 0.0), -1) * has[:, None, None]
        return torch.einsum("nhm,nmhd->nhd", a.to(V.dtype), take(V))


class DinoV2DepthFuse(DinoV2DepthAE):
    name = "dinov2_depth_fuse"
    label = "Ours: image x depth-prior fusion (orthogonal streams)"

    def __init__(self, variant: str = "vits14", width: int = 256, ckpt: str | None = "default",
                 cell: float = 0.3, m: int = 16, **kw):
        super().__init__(variant=variant, width=width, ckpt=None, **kw)
        self.cell, self.m = cell, m
        self.cross = nn.ModuleList(GeoPriorAttention(width) for _ in range(2))
        self.fuse = nn.Linear(2 * width, width)                       # memory input from [image ; geometry]
        self._load(ckpt)

    def mix(self, s, pts, sig, view, k):
        """Cross-view mixing of the image stream of ONE room: s (k*G, w), pts (k*G, 3), sig, view ids.
        This is the only part the baseline mixers (models/mixers.py) replace."""
        nb = cell_neighbours(pts.detach(), view, self.cell, self.m)
        for blk in self.cross:
            s = blk(s, pts, sig, nb)
        return s

    def scene(self, tokens, R, C, intr, mask):
        B, K, D, Gh, Gw = tokens.shape
        G = Gh * Gw
        dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else torch.float32
        x = tokens.to(dt).permute(0, 1, 3, 4, 2).reshape(B, K * G, D)
        m = mask.float()
        center = (C * m[..., None]).sum(1) / m.sum(1, keepdim=True)
        rays = patch_rays(R, C, intr, (Gh, Gw), center[:, None]).reshape(B, K * G, 9)
        tmask = mask[:, :, None].expand(B, K, G).reshape(B, K * G)
        s = self.inp(x) + self.ray(rays)                                              # image stream
        z0 = self.zhead0(s)
        p0 = F.softmax(self.decode(z0), -1)
        lb = self.log_bins
        mu = (p0 * lb).sum(-1)
        std = ((p0 * (lb - mu[..., None]) ** 2).sum(-1)).clamp(min=1e-6).sqrt()      # log-depth spread
        d0 = mu.exp()
        pts = rays[..., 3:6].float() + d0[..., None] * rays[..., 0:3].float()        # 3D point (rel. centre)
        sig = d0 * std
        g = self.demb(z0.to(s.dtype)) + self.pemb(point_code(pts).to(s.dtype))       # geometry stream
        view = torch.arange(K, device=s.device).repeat_interleave(G)
        outs = []
        for b in range(B):                                                            # per room, real views only
            n = int(mask[b].sum()) * G
            sb = self.mix(s[b, :n], pts[b, :n], sig[b, :n], view[:n], n // G)
            outs.append(torch.cat([sb, s[b, n:]]) if n < K * G else sb)
        s = torch.stack(outs)
        h = self.fuse(torch.cat([s, g], -1))
        L = self.read(self.latents.expand(B, -1, -1), h, tmask)
        for blk in self.think:
            L = blk(L)
        wo = self.write(self.nw(h), self.nl(L))
        upd = self.out(wo).view(B, K, Gh, Gw, D).permute(0, 1, 4, 2, 3)
        z = self.zhead(torch.cat([h, wo], -1))
        dl = self.decode(z).view(B, K, Gh, Gw, -1).permute(0, 1, 4, 2, 3)
        shape = lambda e: e.view(B, K, Gh, Gw, -1).permute(0, 1, 4, 2, 3)
        self._z = (shape(z0), shape(z))
        return upd, L, center, dl
