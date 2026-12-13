"""VGGT-style architecture (Wang et al., CVPR 2025), scaled down and trained on OUR data with OUR losses.

The design idea of VGGT, on the same frozen DINOv2 tokens our models use:
  tokens (k views x 14 x 18) + camera rays
    -> [ frame attention (patches within one view)  ->  global attention (all patches of all k views) ] x 3
    -> per-patch depth distribution (DPT-like head, here an MLP on the token)  +  small update of the maps
Like VGGT there is NO scene memory and no query for points outside the views: occupancy comes only from
its estimated depth (space carving, utils/depth.carve) and the seen maps. That is the difference to our
two-stream model, which adds a memory that predicts unseen space.

Differences to the real VGGT (stated, not hidden): frozen DINOv2-S tokens instead of a trained ViT-L
encoder; 6 attention blocks of width 256 instead of 24 x 1024; poses are inputs (VGGT predicts them);
trained on 200 ARKitScenes rooms, not millions of images. Parameter count ~ our model's, for a fair test.

Training: eval/train_geo.py --model dinov2_vggtmini (same depth KL + geometry KL + BYOL + keep as ours).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from models.fusion import Block
from models.geo_stream import DinoV2GeoStream
from utils.rays import patch_rays


class DinoV2VGGTMini(DinoV2GeoStream):
    name = "dinov2_vggtmini"
    label = "VGGT-style (alternating attention), trained on our data"

    def __init__(self, variant: str = "vits14", width: int = 256, heads: int = 8, pairs: int = 3,
                 ckpt: str | None = "default"):
        super().__init__(variant=variant, width=width, ckpt=None)
        # drop the scene memory of the parent (not part of VGGT); keep inp/ray/write-out/depth/occ heads
        del self.latents, self.read, self.think, self.qin, self.qblocks, self.qout, self.write   # gate kept: u = 0
        self.frame = nn.ModuleList(Block(width, heads) for _ in range(pairs))
        self.glob = nn.ModuleList(Block(width, heads) for _ in range(pairs))
        self.nw = nn.LayerNorm(width)
        self.q_const = nn.Parameter(torch.zeros(width))          # no memory: a constant "query code"
        self._load(ckpt)

    def scene(self, tokens, R, C, intr, mask):
        """-> update (B,K,D,Gh,Gw), L (dummy, no memory), centre (B,3), depth logits (B,K,NB,Gh,Gw)."""
        B, K, D, Gh, Gw = tokens.shape
        G = Gh * Gw
        dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else torch.float32
        x = tokens.to(dt).permute(0, 1, 3, 4, 2).reshape(B, K, G, D)
        m = mask.float()
        center = (C * m[..., None]).sum(1) / m.sum(1, keepdim=True)
        rays = patch_rays(R, C, intr, (Gh, Gw), center[:, None]).reshape(B, K, G, 9)
        h0 = self.inp(x) + self.ray(rays)                        # (B, K, G, w)
        outs = []
        if hasattr(self, "mix_batch"):                           # sequential mixers: all rooms step together
            ks = mask.sum(1).tolist()
            step = B if torch.is_grad_enabled() or B <= 6 else 3   # no-grad, many rooms: 3 at a time (memory)
            h = torch.cat([self.mix_batch(h0[i:i + step], rays[i:i + step], ks[i:i + step], G)
                           for i in range(0, B, step)])
            h = h * mask[:, :, None, None].to(h.dtype)
            outs = list(h)
        for b in range(B if not outs else 0):                    # per room: only its real views, no padding mask
            k = int(mask[b].sum())
            h = self.mix_room(h0[b, :k], rays[b, :k], k, G)      # (k, G, w)
            if k < K:
                h = torch.cat([h, h.new_zeros(K - k, G, h.shape[-1])])
            outs.append(h)
        wo = self.nw(torch.stack(outs))                          # (B, K, G, w)
        upd = self.out(wo).view(B, K, Gh, Gw, D).permute(0, 1, 4, 2, 3)
        dl = self.dhead(torch.cat([h0, wo], -1)).view(B, K, Gh, Gw, -1).permute(0, 1, 4, 2, 3)
        return upd, h0.new_zeros(B, 1, h0.shape[-1]), center, dl     # dummy L (no memory)

    def mix_room(self, h, rays, k, G):
        """Cross-view mixing of one room's tokens h (k, G, w); rays (k, G, 9). Subclasses swap this only."""
        for fr, gl in zip(self.frame, self.glob):
            h = fr(h)                                            # frame attention: within each view
            h = gl(h.reshape(1, k * G, -1)).reshape(k, G, -1)    # global attention: across all views
        return h

    def unseen(self, L, center, X):
        """No memory (as in VGGT): nothing is predicted for points the views do not explain."""
        q = self.q_const.expand(len(X), -1)
        return q.new_zeros(len(X), self.out_dim), q

    def forward(self, views):
        import torch.nn.functional as F
        mask = torch.ones(1, views.k, dtype=torch.bool, device=views.tokens.device)
        upd, _, center, dl = self.scene(views.tokens[None], views.R[None], views.C[None], views.intr[None], mask)
        maps = views.tokens.float() + upd[0].float()
        dprob = F.softmax(dl[0].float(), dim=1)

        def query(X):
            o = self.point_all(maps, dprob, views, torch.zeros(1, 1, device=X.device), center[0], X)
            return torch.cat([o["feat"].float(), o["geo"].float(), o["logit"].float()[:, None]], -1)
        return {"maps": maps, "query": query, "depth": dprob}
