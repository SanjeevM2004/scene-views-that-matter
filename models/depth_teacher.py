"""Depth teacher: encodes SENSOR depth into per-patch depth embeddings (privileged, training rooms only).

Stage 1 of the depth-embedding idea (docs/depth_attention.md, docs/references.md §1):
  sensor depth map (192 x 256, metres) -> log depth + valid mask, resized to 196 x 252
    -> patchify 14 x 14 (same grid as DINOv2: 14 x 18 patches) -> 2 transformer blocks over the patch grid
       (context: edges, slopes, layering between neighbouring patches)
    -> z* (64-d, LayerNorm-ed) per patch  -> decoder MLP -> 32-bin depth histogram of the patch
Trained alone as an autoencoder (z* must reconstruct the depth), then FROZEN. A frozen teacher cannot
collapse; its decoder is reused to decode the student's embeddings. Never used at test time.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.fusion import Block
from utils.depth import BINS

EMB = 64
GRID = (14, 18)


class DepthTeacher(nn.Module):
    def __init__(self, width: int = 128, emb: int = EMB, heads: int = 4, depth: int = 2):
        super().__init__()
        self.patch = nn.Conv2d(2, width, kernel_size=14, stride=14)        # (log depth, valid) -> patch grid
        self.pos = nn.Parameter(torch.zeros(1, GRID[0] * GRID[1], width))
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(depth))
        self.to_emb = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, emb), nn.LayerNorm(emb))
        self.decoder = nn.Sequential(nn.Linear(emb, 128), nn.GELU(), nn.Linear(128, len(BINS)))

    def encode(self, depth: torch.Tensor) -> torch.Tensor:
        """depth (B, H, W) metres (0 = invalid) -> z* (B, emb, 14, 18)."""
        valid = (depth > 0).float()
        logd = torch.where(depth > 0, depth.clamp(min=0.05).log(), torch.zeros_like(depth))
        x = torch.stack([logd, valid], 1)
        x = F.interpolate(x, size=(GRID[0] * 14, GRID[1] * 14), mode="nearest")
        h = self.patch(x).flatten(2).transpose(1, 2) + self.pos                  # (B, G, width)
        for blk in self.blocks:
            h = blk(h)
        z = self.to_emb(h)
        return z.transpose(1, 2).reshape(len(depth), -1, *GRID)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """z (..., emb) -> depth-bin logits (..., 32)."""
        return self.decoder(z)
