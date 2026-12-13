"""Frozen DINOv2, with and without training-free cross-view attention.

Both models share the same frozen encoder (and the same cached tokens):
  encode : ViT-S/14 cuts the image into 14x14-pixel patches, so a 192x256 frame is resized to 196x252
           -> a 14 x 18 grid of 384-d tokens per frame.

  dinov2         each view's map = its own DINOv2 tokens. Views never share information (baseline).
  dinov2_xattn   training-free cross-view attention. Every token finds its m most similar tokens in the
                 OTHER views (cosine similarity of DINOv2 features, which tends to match the same object
                 or surface seen from elsewhere; Amir et al. 2021, "Deep ViT Features as Dense Visual
                 Descriptors") and adds their attention-weighted average:
                     t' = (t + sum_j w_j s_j) / 2,   w = softmax(cos(t, s_j) / tau) over the top-m s_j
                 Uses image tokens only: no poses, depth, voxels or labels. With k = 1 there is nothing to
                 attend to, so t' = t.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from models.base import SceneModel
from utils.room import Views

DIMS = {"vits14": 384, "vitb14": 768, "vitl14": 1024, "vitg14": 1536}
MEAN = (0.485, 0.456, 0.406)   # ImageNet normalisation used by DINOv2
STD = (0.229, 0.224, 0.225)
PATCH = 14


class DinoV2(SceneModel):
    """Frozen DINOv2 tokens per view, no information shared between views."""
    name = "dinov2"
    label = "DINOv2 (views independent)"

    def __init__(self, variant: str = "vits14"):
        super().__init__()
        self.variant = variant
        self.token_cache = f"dinov2_{variant}"
        self.out_dim = DIMS[variant]
        self._backbone = None  # loaded on first encode(); not a submodule, so it never enters state_dict

    def backbone(self, device):
        if self._backbone is None:
            m = torch.hub.load("facebookresearch/dinov2", f"dinov2_{self.variant}", verbose=False)
            m.eval().requires_grad_(False)
            object.__setattr__(self, "_backbone", m)
        return self._backbone.to(device)

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        B, _, H, W = images.shape
        Hp, Wp = round(H / PATCH) * PATCH, round(W / PATCH) * PATCH   # 192x256 -> 196x252
        x = F.interpolate(images, size=(Hp, Wp), mode="bilinear", align_corners=False)
        x = (x - x.new_tensor(MEAN).view(1, 3, 1, 1)) / x.new_tensor(STD).view(1, 3, 1, 1)
        t = self.backbone(images.device).forward_features(x)["x_norm_patchtokens"]   # (B, Gh*Gw, D)
        return t.reshape(B, Hp // PATCH, Wp // PATCH, -1).permute(0, 3, 1, 2)     # (B, D, Gh, Gw)

    def forward(self, views: Views) -> torch.Tensor:
        return views.tokens.float()                               # (k, D, Gh, Gw)


class DinoV2CrossAttn(DinoV2):
    name = "dinov2_xattn"
    label = "DINOv2 + cross-view attention"

    def __init__(self, variant: str = "vits14", top_m: int = 8, tau: float = 0.1):
        super().__init__(variant)
        self.top_m, self.tau = top_m, tau     # fixed, not tuned

    @torch.no_grad()
    def forward(self, views: Views) -> torch.Tensor:
        tok = views.tokens.float()                                # (k, D, Gh, Gw)
        k, D, Gh, Gw = tok.shape
        if k == 1:
            return tok
        T = tok.flatten(2).transpose(1, 2)                        # (k, G, D), G = Gh*Gw tokens per view
        Tn = F.normalize(T, dim=-1)
        flat, flat_n = T.reshape(-1, D), Tn.reshape(-1, D)        # (k*G, D)
        G = T.shape[1]
        own = torch.arange(k, device=tok.device).repeat_interleave(G)   # which view each flat token is from
        out = torch.empty_like(T)
        m = min(self.top_m, (k - 1) * G)
        for i in range(k):                                        # one view at a time keeps memory at G x k*G
            sim = Tn[i] @ flat_n.T                                # (G, k*G) cosine similarity
            sim[:, own == i] = -2                                 # attend to OTHER views only
            val, idx = sim.topk(m, dim=1)                         # (G, m)
            w = torch.softmax(val / self.tau, dim=1)
            out[i] = (T[i] + (w[..., None] * flat[idx]).sum(1)) / 2
        return out.transpose(1, 2).reshape(k, D, Gh, Gw)
