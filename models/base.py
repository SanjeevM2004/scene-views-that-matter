"""The interface every scene model implements, so `eval/` can evaluate any of them the same way.

A scene model turns k views of a room into a representation of the room:

    images of k views --encode--> per-frame tokens (k, D, Gh, Gw) --forward(views)--> maps (k, out_dim, Gh, Gw)

  encode(images)   one frame at a time: (B, 3, H, W) in [0, 1], upright -> (B, D, Gh, Gw)
  forward(views)   all k views together -> one map per input view, aligned with that view's camera
                   (map[i] at grid cell (r, c) describes what view i shows at that patch, after the model
                   has had the chance to combine information from all k views)

What a model may NOT do: look at the evaluation questions (3D query points, labels, depth, meshes).
How the maps are read is fixed and lives in eval/probe.py (project a 3D point into each view, read the map
there, average over views). So the representation cannot change how it is evaluated; it can only change
what the maps contain.

If `token_cache` is set, encode() is frozen and depends only on the frame, so the pipeline caches
its output once per room as  data/processed/packs/<vid>/feats_<token_cache>.npy  and never re-runs it.
A trainable encoder must set token_cache = None.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from utils.room import Views


class SceneModel(nn.Module, ABC):
    name: str = "base"               # registry name; also the results folder name
    label: str = "base"              # human-readable name for plots
    token_cache: str | None = None   # cache key for frozen per-frame tokens (None = encode on the fly)
    out_dim: int = 0                 # channels of the output maps

    @abstractmethod
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """(B, 3, H, W) float in [0, 1], upright -> (B, D, Gh, Gw) tokens."""

    @abstractmethod
    def forward(self, views: Views) -> torch.Tensor:
        """k >= 1 views (tokens + cameras) -> (k, out_dim, Gh, Gw) maps, one per view, aligned with its camera."""
