"""Depth-grounded two-stream model: depth knowledge distilled from a sensor-depth AUTOENCODER, and views
aggregated mainly by depth (batch model: all k views at once).

  TEACHER (training only, frozen)  autoencoder on sensor depth (models/depth_teacher.py, eval/train_depth_teacher.py)
                                   encoder: depth patch -> z* (64-d)      decoder: z -> 32 depth bins
  STUDENT DEPTH                    z_hat = E(DINOv2 token + camera ray) (64-d)   per patch
                                   distillation: 1 - cos(z_hat, z*)   (no depth-histogram KL)
                                   depth distribution = frozen teacher decoder(z_hat)
  DEPTH-BASED AGGREGATION
    memory   each patch is placed in 3D: p = camera + E[depth] * ray; the scene memory attends to
             token + ray + depth embedding(z_hat) + Fourier code of p   (patches meet by 3D place)
    reading  f_seen(x) = sum_v w_v f_v(x) / sum_v w_v,  w_v = P(x is the visible surface in view v) + 0.05
             (views where x is free space or hidden behind a surface count little)
  GEOMETRY / UNSEEN / OCCUPANCY    as models/geo_stream.py (carving with the depth distributions,
                                   memory query for unseen space, occupancy logit)

Test time: images (DINOv2 tokens) + poses only. Sensor depth is a training target via the frozen encoder.
Training: eval/train_geo.py --model dinov2_depth_ae  (embedding distillation replaces depth KL).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.geo_stream import DinoV2GeoStream
from models.two_stream import FREQS, point_code
from utils.depth import LOG_STEP
from utils.paths import CHECKPOINTS
from utils.rays import patch_rays
from utils.room import Views
from utils.sampling import sample_maps


class DinoV2DepthAE(DinoV2GeoStream):
    name = "dinov2_depth_ae"
    label = "Ours: depth-AE distilled, depth-aggregated (batch)"

    def __init__(self, variant: str = "vits14", width: int = 256, ckpt: str | None = "default", **kw):
        from models.depth_teacher import EMB, DepthTeacher
        super().__init__(variant=variant, width=width, ckpt=None, **kw)
        del self.dhead
        self.emb = EMB
        self.zhead0 = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(),
                                    nn.Linear(width, EMB), nn.LayerNorm(EMB))           # per view, before memory
        self.zhead = nn.Sequential(nn.LayerNorm(2 * width), nn.Linear(2 * width, width), nn.GELU(),
                                   nn.Linear(width, EMB), nn.LayerNorm(EMB))            # refined with scene context
        self.demb = nn.Sequential(nn.Linear(EMB, width), nn.GELU(), nn.Linear(width, width))
        self.pemb = nn.Sequential(nn.Linear(3 + 6 * len(FREQS), width), nn.GELU(), nn.Linear(width, width))
        teacher = DepthTeacher()
        tpath = CHECKPOINTS / "depth_teacher" / "model.pt"
        assert tpath.exists(), "train the depth autoencoder first: python eval/train_depth_teacher.py"
        teacher.load_state_dict(torch.load(tpath, map_location="cpu")["model"])
        self.tdec = teacher.decoder.requires_grad_(False)                                # frozen teacher decoder
        self._load(ckpt)

    def train(self, mode: bool = True):
        super().train(mode)
        self.tdec.eval()
        return self

    def decode(self, z):
        """z (..., 64) -> depth logits (..., NB) through the frozen teacher decoder."""
        return self.tdec(z.float())

    # ------------------------------------------------------------------ scene (batched)
    def scene(self, tokens, R, C, intr, mask):
        """-> update (B,K,D,Gh,Gw), memory L, centre, depth logits (B,K,NB,Gh,Gw), embeddings z0, z (B,K,64,Gh,Gw)."""
        B, K, D, Gh, Gw = tokens.shape
        G = Gh * Gw
        dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else torch.float32
        x = tokens.to(dt).permute(0, 1, 3, 4, 2).reshape(B, K * G, D)
        m = mask.float()
        center = (C * m[..., None]).sum(1) / m.sum(1, keepdim=True)
        rays = patch_rays(R, C, intr, (Gh, Gw), center[:, None]).reshape(B, K * G, 9)
        tmask = mask[:, :, None].expand(B, K, G).reshape(B, K * G)
        h = self.inp(x) + self.ray(rays)
        z0 = self.zhead0(h)                                                   # (B, KG, 64)
        p0 = F.softmax(self.decode(z0), -1)
        d0 = (p0 * self.log_bins.exp()).sum(-1, keepdim=True)                 # expected depth (m)
        pts = rays[..., 3:6].float() + d0 * rays[..., 0:3].float()            # 3D patch position (rel. centre)
        h = h + self.demb(z0.to(h.dtype)) + self.pemb(point_code(pts).to(h.dtype))
        L = self.read(self.latents.expand(B, -1, -1), h, tmask)
        for blk in self.think:
            L = blk(L)
        wo = self.write(self.nw(h), self.nl(L))
        upd = self.out(wo).view(B, K, Gh, Gw, D).permute(0, 1, 4, 2, 3)
        z = self.zhead(torch.cat([h, wo], -1))
        dl = self.decode(z).view(B, K, Gh, Gw, -1).permute(0, 1, 4, 2, 3)
        shape = lambda e: e.view(B, K, Gh, Gw, -1).permute(0, 1, 4, 2, 3)
        self._z = (shape(z0), shape(z))                                       # for the distillation loss
        return upd, L, center, dl

    # ------------------------------------------------------------------ points (one room)
    def point_all(self, maps, dprob, views: Views, L, center, X, chunk: int = 8192) -> dict:
        outs = {k: [] for k in ("feat", "geo", "logit", "S", "Fr", "n")}
        chunk = min(chunk, max(512, 2 ** 17 // max(maps.shape[0], 1)))   # bounded memory for many views; same numbers
        for s in range(0, len(X), chunk):
            x = X[s:s + chunk]
            feat, valid, _ = sample_maps(maps, views, x)                       # (k,N,D), (k,N)
            p, _, z = sample_maps(dprob, views, x)                             # (k,N,NB), depth of x per view
            d = self.log_bins - z.clamp(min=0.05).log()[..., None]
            surf = (p * torch.exp(-0.5 * (d / LOG_STEP) ** 2)).sum(-1)         # P(x is the visible surface)
            w = valid.float() * (surf + 0.05)
            n = valid.float().sum(0)[:, None]
            seen = (feat * w[..., None]).sum(0) / w.sum(0).clamp(min=1e-6)[:, None]
            u, q = self.unseen(L, center, x)
            g = torch.sigmoid(self.gate(torch.cat([q, torch.log1p(n).to(q.dtype)], -1)))
            geo, _, S, Fr = self.geometry(dprob, views, x)
            logit = self.occ(torch.cat([geo.to(q.dtype), torch.log1p(n).to(q.dtype), q], -1))[:, 0]
            for key, val in (("feat", seen + g * u), ("geo", geo), ("logit", logit), ("S", S), ("Fr", Fr), ("n", n)):
                outs[key].append(val)
        return {k: torch.cat(v) for k, v in outs.items()}
