"""Ours: a STREAMING scene representation, updated view by view (fixed-size state).

How views enter: one at a time, in order. Each view updates the state once and is then discarded.
The state (same size for k = 1 or k = 100):
  M  memory, 128 slots x 256        learned GATED update per view:
        cand = CrossAttn(M <- patches of view t)            what view t adds
        g    = sigmoid(W [M, cand])                          per-slot gate: overwrite vs. keep
        M    = (1 - g) * M + g * cand,  then a self-attention refinement
  G  3D evidence grid (20 cm cells, 64 x 64 x 25 = 12.8 x 12.8 x 5 m around the FIRST camera)
        each view's ESTIMATED depth (per-patch distribution, head on [patch, memory context]) adds
        surface / free / hidden evidence to the cells it sees (space carving, utils/depth.carve rule);
        the accumulation itself is not back-propagated (the depth head is trained by the depth KL)
Answer at a 3D point x (query): geometry = grid evidence at x (trilinear); memory feature q(x) = x attends to M;
  output [feature (384), geo (4), occupancy logit (1)]. No per-view maps are stored.

Inputs: frozen DINOv2 tokens + camera poses/intrinsics of each view. Never depth, labels or meshes at test time.
Kept as the base of models/depth_attention.py (ablation row b); its own trainer was an early experiment.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.dinov2 import DIMS, DinoV2
from models.fusion import Attention, Block
from models.two_stream import FREQS, point_code
from utils.depth import BINS, LOG_STEP
from utils.paths import CHECKPOINTS
from utils.rays import patch_rays
from utils.room import Views

CELL, NXY, NZ, ZLO = 0.2, 64, 25, -3.0      # grid: 20 cm cells, xy +-6.4 m, z from -3 m to +2 m (camera height = 0)


def grid_centres(origin: torch.Tensor) -> torch.Tensor:
    """origin (B, 3) -> cell centres (B, NXY*NXY*NZ, 3), z-fastest order matching G (B, 3, NXY, NXY, NZ)."""
    dev = origin.device
    ax = (torch.arange(NXY, device=dev) + 0.5) * CELL - NXY * CELL / 2
    az = (torch.arange(NZ, device=dev) + 0.5) * CELL + ZLO
    gx, gy, gz = torch.meshgrid(ax, ax, az, indexing="ij")
    off = torch.stack([gx, gy, gz], -1).reshape(-1, 3)
    return origin[:, None, :] + off[None]


def carve_one_view(dprob, R, C, intr, X, log_bins, hw=(192, 256)):
    """Batched over rooms, ONE view each. dprob (B, NB, Gh, Gw), R (B,3,3), C (B,3), intr (B,4), X (B,N,3)
    -> surface, free, hidden evidence (B, N) of this view (0 where x is outside the view)."""
    H, W = hw
    q = torch.einsum("bnj,bji->bni", X - C[:, None], R)                       # world -> camera
    z = q[..., 2]
    zs = z.clamp(min=1e-3)
    fx, fy, cx, cy = (intr[:, i, None] for i in range(4))
    u, v = fx * q[..., 0] / zs + cx, fy * q[..., 1] / zs + cy
    g = torch.stack([2 * (u + 0.5) / W - 1, 2 * (v + 0.5) / H - 1], -1)
    valid = (z > 0.1) & (z < 8.0) & (g.abs() < 1).all(-1)
    p = F.grid_sample(dprob.float(), g[:, :, None].float(), align_corners=False)[..., 0].transpose(1, 2)  # (B,N,NB)
    d = log_bins - z.clamp(min=0.05).log()[..., None]
    sig = LOG_STEP
    surf = (p * torch.exp(-0.5 * (d / sig) ** 2)).sum(-1)
    free = (p * torch.sigmoid((d - 2 * sig) / (0.5 * sig))).sum(-1)
    hid = (p * torch.sigmoid((-d - 2 * sig) / (0.5 * sig))).sum(-1)
    v = valid.float()
    return surf * v, free * v, hid * v


class DinoV2Stream(DinoV2):
    name = "dinov2_stream"
    label = "Ours: streaming state (memory + evidence grid)"

    def __init__(self, variant: str = "vits14", width: int = 256, latents: int = 128, heads: int = 8,
                 ckpt: str | None = "default"):
        super().__init__(variant)
        D = DIMS[variant]
        self.D = D
        self.out_dim = 0                                     # no per-view maps: the probe reads only the query
        self.query_dim = D + 4 + 1
        nb = len(BINS)
        self.register_buffer("log_bins", torch.tensor(BINS).log())
        self.inp = nn.Linear(D, width)
        self.ray = nn.Sequential(nn.Linear(9, width), nn.GELU(), nn.Linear(width, width))
        self.init_mem = nn.Parameter(torch.randn(latents, width) * 0.02)
        self.upd = Block(width, heads)                       # cand = CrossAttn(M <- view patches)
        self.gate = nn.Linear(2 * width, width)
        self.think = Block(width, heads)                     # self-attention refinement of the memory
        self.ctx = Attention(width, heads)                   # patch reads the memory (context for depth)
        self.nh, self.nm = nn.LayerNorm(width), nn.LayerNorm(width)
        self.dhead = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, nb))
        self.qin = nn.Sequential(nn.Linear(3 + 6 * len(FREQS), width), nn.GELU(), nn.Linear(width, width))
        self.qblocks = nn.ModuleList(Block(width, heads) for _ in range(2))
        self.qout = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, D))
        self.occ = nn.Sequential(nn.Linear(4 + width, width), nn.GELU(), nn.Linear(width, 1))
        self.trained = False
        path = (CHECKPOINTS / self.name / "model.pt") if ckpt == "default" else (Path(ckpt) if ckpt else None)
        if path is not None and path.exists():
            self.load_state_dict(torch.load(path, map_location="cpu")["model"])
            self.trained = True
            print(f"[{self.name}] loaded weights {path}")
        elif ckpt:
            print(f"[{self.name}] WARNING no weights at {path}: untrained")

    # ------------------------------------------------------------------ state
    def init_state(self, C0: torch.Tensor) -> dict:
        """C0 (B, 3) first camera centre -> empty state anchored there."""
        B = len(C0)
        return {"M": self.init_mem.expand(B, -1, -1), "origin": C0,
                "G": C0.new_zeros(B, 3, NXY, NXY, NZ), "cells": grid_centres(C0)}

    def step(self, state: dict, tokens, R, C, intr, active=None):
        """Add ONE view per room: tokens (B, D, Gh, Gw), R (B,3,3), C (B,3), intr (B,4), active (B,) bool.
        -> new state, depth logits (B, NB, Gh, Gw)."""
        B, D, Gh, Gw = tokens.shape
        dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else torch.float32
        x = tokens.to(dt).flatten(2).transpose(1, 2)                                   # (B, G, D)
        rays = patch_rays(R, C, intr, (Gh, Gw), state["origin"])                        # (B, G, 9)
        h = self.inp(x) + self.ray(rays)
        M = state["M"]
        cand = self.upd(M, h)
        g = torch.sigmoid(self.gate(torch.cat([M, cand], -1)))
        M_new = self.think((1 - g) * M + g * cand)
        ctx = self.ctx(self.nh(h), self.nm(M_new))
        dl = self.dhead(torch.cat([h, ctx], -1)).transpose(1, 2).reshape(B, -1, Gh, Gw)
        with torch.no_grad():   # evidence fusion = deterministic accumulation of the ESTIMATED depth (no backprop:
            #                     102k cells x 32 bins per view would not fit; the depth head learns from the depth KL)
            s, f, hd = carve_one_view(F.softmax(dl.detach().float(), 1), R, C, intr, state["cells"], self.log_bins)
            ev = torch.stack([s, f, hd], 1).reshape(B, 3, NXY, NXY, NZ)
        if active is not None:
            a = active.float()
            M_new = torch.where(active[:, None, None], M_new, M)
            ev = ev * a[:, None, None, None, None]
        return {**state, "M": M_new, "G": state["G"] + ev.to(state["G"].dtype)}, dl

    def stream(self, tokens, R, C, intr, mask=None):
        """tokens (B, K, D, Gh, Gw) ... mask (B, K): stream the K views in order -> final state, depth logits list."""
        B, K = tokens.shape[:2]
        st = self.init_state(C[:, 0])
        dls = []
        for t in range(K):
            st, dl = self.step(st, tokens[:, t], R[:, t], C[:, t], intr[:, t], None if mask is None else mask[:, t])
            dls.append(dl)
        return st, dls

    # ------------------------------------------------------------------ queries
    def point_all(self, state: dict, b: int, X: torch.Tensor, chunk: int = 8192) -> dict:
        """What the state says about points X (N, 3) of room b: feature, geo, logit, S, F."""
        outs = {k: [] for k in ("feat", "geo", "logit", "S", "Fr")}
        G = state["G"][b:b + 1].float()                                                 # (1, 3, NX, NY, NZ)
        o = state["origin"][b]
        M = state["M"][b:b + 1]
        half = NXY * CELL / 2
        for s in range(0, len(X), chunk):
            x = X[s:s + chunk]
            rel = x - o
            gx = rel[:, 0] / half
            gy = rel[:, 1] / half
            gz = 2 * (rel[:, 2] - ZLO) / (NZ * CELL) - 1
            # grid_sample 3D: G (1, C, D=NX, H=NY, W=NZ); coords (x->W, y->H, z->D) = (gz, gy, gx)
            coords = torch.stack([gz, gy, gx], -1)[None, :, None, None].to(G.dtype)
            ev = F.grid_sample(G, coords, align_corners=False)[0, :, :, 0, 0].T              # (n, 3)
            S, Fr, Hd = ev[:, 0], ev[:, 1], ev[:, 2]
            share = (S + 0.1) / (S + Fr + 0.2)
            geo = torch.cat([torch.stack([torch.log1p(S), torch.log1p(Fr), torch.log1p(Hd)], -1) / math.log(101),
                             share[:, None]], -1)
            q = self.qin(point_code(rel))[None]
            for blk in self.qblocks:
                q = blk(q, M)
            q = q[0]
            feat = self.qout(q)
            logit = self.occ(torch.cat([geo.to(q.dtype), q], -1))[:, 0]
            for k, v in (("feat", feat), ("geo", geo), ("logit", logit), ("S", S), ("Fr", Fr)):
                outs[k].append(v)
        return {k: torch.cat(v) for k, v in outs.items()}

    def forward(self, views: Views) -> dict:
        """Stream the k views of one room in order; return the query of the final state (no maps)."""
        st, _ = self.stream(views.tokens[None], views.R[None], views.C[None], views.intr[None])

        def query(X):
            o = self.point_all(st, 0, X)
            return torch.cat([o["feat"].float(), o["geo"].float(), o["logit"].float()[:, None]], -1)
        return {"maps": None, "query": query, "state_bytes": sum(v.numel() * v.element_size()
                                                                 for k, v in st.items() if k in ("M", "G"))}
