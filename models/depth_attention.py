"""Streaming visual values fused ONLY by depth-embedding/geometric assignments."""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from models.stream import CELL, NXY, NZ, ZLO, DinoV2Stream, carve_one_view
from models.two_stream import FREQS, point_code
from utils.paths import CHECKPOINTS
from utils.rays import patch_rays


class DinoV2DepthAttention(DinoV2Stream):
    name = "dinov2_depth_attention"
    label = "DINOv2 streaming depth-guided attention"

    def __init__(self, variant="vits14", width=256, latents=128, heads=8,
                 geometry_prior=True, spatial_scale=0.6, ckpt="default"):
        super().__init__(variant, width, latents, heads, ckpt=None)
        if spatial_scale <= 0 or latents < 1:
            raise ValueError("spatial_scale and latents must be positive")
        # No visual-content attention or visual gate is used to update memory.
        del self.upd, self.gate, self.think, self.ctx, self.nh, self.nm
        self.geometry_prior, self.spatial_scale = geometry_prior, spatial_scale
        self.depth_embed = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(),
                                         nn.Linear(width, width))
        self.value = nn.Linear(self.D, width)
        self.dhead = nn.Linear(width, len(self.log_bins))
        self.depth_q, self.depth_k = nn.Linear(width, width), nn.Linear(width, width)
        # The spatial reader must know WHERE each accumulated visual value lives.
        self.memory_position = nn.Linear(3 + 6 * len(FREQS), width)
        self.memory_depth = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width))
        path = CHECKPOINTS / self.name / "model.pt" if ckpt == "default" else Path(ckpt) if ckpt else None
        if path is not None and path.exists():
            saved = torch.load(path, map_location="cpu")
            cfg = saved.get("args", {})
            self.geometry_prior = not cfg.get("no_geometry_prior", not geometry_prior)
            self.spatial_scale = cfg.get("spatial_scale", spatial_scale)
            self.load_state_dict(saved["model"])
            self.trained = True
            print(f"[{self.name}] loaded weights {path}")
        elif ckpt:
            print(f"[{self.name}] WARNING no weights at {path}: untrained")

    def init_state(self, C0):
        st = super().init_state(C0)
        B, M, W = st["M"].shape
        st.update(M=C0.new_zeros(B, M, W), Z=C0.new_zeros(B, M, W),
                  P=C0.new_zeros(B, M, 3), mass=C0.new_zeros(B, M, 1))
        return st

    def assignments(self, Z, P, z, points):
        """(B,M,G) incoming-patch assignment; no visual values in Q, K or bias."""
        q = F.normalize(self.depth_q(Z).float(), dim=-1)
        key = F.normalize(self.depth_k(z).float(), dim=-1)
        logits = (q @ key.transpose(1, 2)) / 0.1
        if self.geometry_prior:
            dist2 = (P.float()[:, :, None] - points.float()[:, None]).square().sum(-1)
            logits = logits - dist2 / (2 * self.spatial_scale ** 2)
        return logits.softmax(dim=1)  # each patch distributes its evidence across slots

    def step(self, state, tokens, R, C, intr, active=None):
        B, _D, Gh, Gw = tokens.shape
        x = tokens.flatten(2).transpose(1, 2).to(self.inp.weight.dtype)
        rays = patch_rays(R, C, intr, (Gh, Gw), state["origin"])
        h = self.inp(x) + self.ray(rays)
        z = self.depth_embed(h)
        dl = self.dhead(z).transpose(1, 2).reshape(B, -1, Gh, Gw)
        prob = dl.float().softmax(dim=1)
        depth = (prob * self.log_bins.exp()[None, :, None, None]).sum(1).flatten(1)
        # Depth is camera z, whereas patch_rays returns UNIT world directions.
        direction = rays[..., :3].float()
        cos_z = (direction * R[:, :, 2].float()[:, None]).sum(-1).clamp(min=1e-4)
        points = C.float()[:, None] + direction * (depth / cos_z)[..., None]
        M = state["M"].shape[1]
        seed = torch.linspace(0, Gh * Gw - 1, M, device=tokens.device).long()
        fresh = state["mass"].sum((1, 2)) == 0
        Z = torch.where(fresh[:, None, None], z[:, seed].float(), state["Z"])
        P = torch.where(fresh[:, None, None], points[:, seed], state["P"])
        a = self.assignments(Z, P, z, points)
        if active is not None:
            a = a * active[:, None, None]
        added = a.sum(-1, keepdim=True)
        mass = state["mass"] + added

        def merge(old, values):
            return (old * state["mass"] + a @ values.float()) / mass.clamp(min=1e-6)

        new = {**state, "M": merge(state["M"], self.value(x)), "Z": merge(state["Z"], z),
               "P": merge(state["P"], points), "mass": mass}
        # Same fixed evidence-grid machinery as the original streaming model.
        with torch.no_grad():
            s, f, hd = carve_one_view(prob.detach(), R, C, intr, state["cells"], self.log_bins)
            ev = torch.stack([s, f, hd], 1).reshape_as(state["G"])
            if active is not None:
                ev = ev * active[:, None, None, None, None]
            new["G"] = state["G"] + ev
        return new, dl

    def point_all(self, state, b, X, chunk=8192):
        """Expose paired depth embeddings and anchors to the inherited point-query decoder.

        This read-time decoding does not change encoder fusion assignments.
        """
        relative = state["P"] - state["origin"][:, None]
        memory = state["M"] + self.memory_depth(state["Z"]) + self.memory_position(point_code(relative))
        return super().point_all({**state, "M": memory}, b, X, chunk)

    def forward(self, views):
        rep = super().forward(views)
        M, W = len(self.init_mem), self.init_mem.shape[1]
        rep["state_bytes"] += M * (W + 3 + 1) * 4  # depth memory, anchors, masses
        return rep


class DinoV2DepthDistill(DinoV2DepthAttention):
    """Depth-guided streaming memory whose keys are DISTILLED depth embeddings (docs/references.md section 1).

    Differences to DinoV2DepthAttention (kept unchanged above):
      1. depth embedding  z_hat = to_teacher(z) (64-d) is trained to match the frozen SENSOR-depth teacher's z*
         (models/depth_teacher.py) and is decoded by the teacher's frozen decoder -> depth bins. So the keys that
         decide fusion are genuine depth representations, not free visual features.
      2. new slots: memory starts EMPTY; patches that match no existing slot (a learned "no match" logit wins)
         start new slots (spread out by farthest-point sampling), up to `spawn` per view while slots are free.
      3. confidence weighting: each patch's contribution is weighted by its depth confidence
         (1 - entropy of its 32-bin distribution / log 32), like precision-weighted depth fusion.
      4. queries attend only to occupied slots.
    """
    name = "dinov2_depth_distill"
    label = "Ours: streaming, depth-distilled keys"

    def __init__(self, variant="vits14", width=256, latents=128, heads=8, geometry_prior=True,
                 spatial_scale=0.6, spawn=24, ckpt="default"):
        from models.depth_teacher import EMB, DepthTeacher
        super().__init__(variant, width, latents, heads, geometry_prior, spatial_scale, ckpt=None)
        self.spawn, self.emb = spawn, EMB
        self.to_teacher = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, EMB), nn.LayerNorm(EMB))
        self.depth_q, self.depth_k = nn.Linear(EMB, width), nn.Linear(EMB, width)
        self.memory_depth = nn.Sequential(nn.LayerNorm(EMB), nn.Linear(EMB, width))
        self.no_match = nn.Parameter(torch.tensor(0.0))
        teacher = DepthTeacher()
        tpath = CHECKPOINTS / "depth_teacher" / "model.pt"
        if tpath.exists():
            teacher.load_state_dict(torch.load(tpath, map_location="cpu")["model"])
        self.tdec = teacher.decoder.requires_grad_(False)           # frozen teacher decoder
        self._embs = []                                               # z_hat per streamed view (for training)
        path = CHECKPOINTS / self.name / "model.pt" if ckpt == "default" else Path(ckpt) if ckpt else None
        if path is not None and path.exists():
            saved = torch.load(path, map_location="cpu")
            self.load_state_dict(saved["model"])
            self.trained = True
            print(f"[{self.name}] loaded weights {path}")
        elif ckpt:
            print(f"[{self.name}] WARNING no weights at {path}: untrained")

    def init_state(self, C0):
        st = DinoV2Stream.init_state(self, C0)
        B, M, W = st["M"].shape
        st.update(M=C0.new_zeros(B, M, W), Z=C0.new_zeros(B, M, self.emb),
                  P=C0.new_zeros(B, M, 3), mass=C0.new_zeros(B, M, 1))
        self._embs = []
        return st

    @staticmethod
    def _fps(points, cand, n):
        """Farthest-point sampling of n indices among candidate patch indices `cand` (1-D tensor)."""
        if len(cand) <= n:
            return cand
        pts = points[cand]
        chosen = [0]
        d = (pts - pts[0]).square().sum(-1)
        for _ in range(n - 1):
            j = int(d.argmax())
            chosen.append(j)
            d = torch.minimum(d, (pts - pts[j]).square().sum(-1))
        return cand[torch.tensor(chosen, device=cand.device)]

    def step(self, state, tokens, R, C, intr, active=None):
        B, _D, Gh, Gw = tokens.shape
        x = tokens.flatten(2).transpose(1, 2).to(self.inp.weight.dtype)
        rays = patch_rays(R, C, intr, (Gh, Gw), state["origin"])
        h = self.inp(x) + self.ray(rays)
        zh = self.to_teacher(self.depth_embed(h))                                # (B, G, 64) distilled
        dl = self.tdec(zh).transpose(1, 2).reshape(B, -1, Gh, Gw)                 # frozen teacher decoder
        if self.training:
            self._embs.append(zh.transpose(1, 2).reshape(B, -1, Gh, Gw))
        prob = dl.float().softmax(dim=1)
        conf = (1 + (prob * prob.clamp(min=1e-8).log()).sum(1) / math.log(prob.shape[1])).flatten(1)  # (B, G)
        depth = (prob * self.log_bins.exp()[None, :, None, None]).sum(1).flatten(1)
        direction = rays[..., :3].float()
        cos_z = (direction * R[:, :, 2].float()[:, None]).sum(-1).clamp(min=1e-4)
        points = C.float()[:, None] + direction * (depth / cos_z)[..., None]
        values = self.value(x).float()
        used = state["mass"][..., 0] > 0                                           # (B, M) occupied slots
        q = F.normalize(self.depth_q(state["Z"].to(zh.dtype)).float(), dim=-1)
        key = F.normalize(self.depth_k(zh).float(), dim=-1)
        logits = (q @ key.transpose(1, 2)) / 0.1                                   # (B, M, G)
        if self.geometry_prior:
            dist2 = (state["P"].float()[:, :, None] - points[:, None]).square().sum(-1)
            logits = logits - dist2 / (2 * self.spatial_scale ** 2)
        logits = logits.masked_fill(~used[..., None], float("-inf"))
        nm = self.no_match.float().expand(B, 1, logits.shape[-1])
        a_full = torch.cat([logits, nm], 1).softmax(dim=1)                         # (B, M+1, G)
        a, novel = a_full[:, :-1], a_full[:, -1]                                   # novelty = P(no match)
        wgt = conf if active is None else conf * active[:, None].float()
        a = a * wgt[:, None]
        mass = state["mass"] + a.sum(-1, keepdim=True)

        def merge(old, vals):
            return (old.float() * state["mass"] + a @ vals.float()) / mass.clamp(min=1e-6)

        M_new, Z_new, P_new = merge(state["M"], values), merge(state["Z"], zh), merge(state["P"], points)
        M_new, Z_new, P_new, mass = M_new.clone(), Z_new.clone(), P_new.clone(), mass.clone()
        for b in range(B):                                                         # start new slots
            if active is not None and not bool(active[b]):
                continue
            free = torch.nonzero(~used[b]).flatten()
            cand = torch.nonzero(novel[b] > 0.5).flatten()
            if len(free) == 0 or len(cand) == 0:
                continue
            pick = self._fps(points[b].detach(), cand, min(self.spawn, len(free)))
            slots = free[:len(pick)]
            M_new[b, slots] = values[b, pick]
            Z_new[b, slots] = zh[b, pick].float()
            P_new[b, slots] = points[b, pick]
            mass[b, slots] = conf[b, pick, None].detach().clamp(min=1e-3)
        new = {**state, "M": M_new, "Z": Z_new, "P": P_new, "mass": mass}
        with torch.no_grad():
            s, f, hd = carve_one_view(prob.detach(), R, C, intr, state["cells"], self.log_bins)
            ev = torch.stack([s, f, hd], 1).reshape_as(state["G"])
            if active is not None:
                ev = ev * active[:, None, None, None, None]
            new["G"] = state["G"] + ev
        return new, dl

    def point_all(self, state, b, X, chunk=8192):
        """Query the occupied slots only (empty slots are masked out of the attention)."""
        relative = state["P"] - state["origin"][:, None]
        memory = (state["M"].float() + self.memory_depth(state["Z"].float()).float()
                  + self.memory_position(point_code(relative.float())).float())
        used = state["mass"][b:b + 1, :, 0] > 0
        if not bool(used.any()):
            used = torch.ones_like(used)
        outs = {k: [] for k in ("feat", "geo", "logit", "S", "Fr")}
        G = state["G"][b:b + 1].float()
        o = state["origin"][b]
        Mb = memory[b:b + 1]
        half = NXY * CELL / 2
        for s in range(0, len(X), chunk):
            xx = X[s:s + chunk]
            rel = xx - o
            coords = torch.stack([2 * (rel[:, 2] - ZLO) / (NZ * CELL) - 1, rel[:, 1] / half, rel[:, 0] / half], -1)
            ev = F.grid_sample(G, coords[None, :, None, None].to(G.dtype), align_corners=False)[0, :, :, 0, 0].T
            S, Fr, Hd = ev[:, 0], ev[:, 1], ev[:, 2]
            share = (S + 0.1) / (S + Fr + 0.2)
            geo = torch.cat([torch.stack([torch.log1p(S), torch.log1p(Fr), torch.log1p(Hd)], -1) / math.log(101),
                             share[:, None]], -1)
            qq = self.qin(point_code(rel))[None]
            for blk in self.qblocks:
                qq = blk(qq, Mb.to(qq.dtype), used)
            qq = qq[0]
            feat = self.qout(qq)
            logit = self.occ(torch.cat([geo.to(qq.dtype), qq], -1))[:, 0]
            for k, v in (("feat", feat), ("geo", geo), ("logit", logit), ("S", S), ("Fr", Fr)):
                outs[k].append(v)
        return {k: torch.cat(v) for k, v in outs.items()}
