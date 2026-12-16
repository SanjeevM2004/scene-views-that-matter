"""A room pack (data/processed/packs/<video_id>) loaded as tensors, and the k-view input given to models.

  Room.X       (N, 3)   labelled voxel centres (metres): occupied first, then free
  Room.y       (N,)     ground truth: 1 = occupied (surface seen by the pool), 0 = free (a depth ray passed)
  Room.tokens  (P, D, Gh, Gw)  cached per-frame encoder tokens of the P pool frames (if loaded)
  Room.views(S)        -> Views for the pool frames S (greedy order: S = arange(k) is "the first k views")
  Room.observed(S)     -> which labelled voxels the views S actually observed (the geometry-only oracle)
  Room.observed_counts(S) -> how many of the views S observed each labelled voxel (occ as surface, free as empty)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass
class Views:
    """What a model gets for k views. Tokens are in sensor orientation, aligned with intr."""
    tokens: torch.Tensor | None   # (k, D, Gh, Gw), or None if the model encodes images itself
    R: torch.Tensor               # (k, 3, 3) camera-to-world rotation
    C: torch.Tensor               # (k, 3)    camera centre (world, metres)
    intr: torch.Tensor            # (k, 4)    fx, fy, cx, cy (pixels)
    idx: np.ndarray               # (k,)      which pool frames these are
    pack: Path | None = None      # the room pack these views come from (for per-room caches)

    @property
    def k(self) -> int:
        return len(self.idx)


class Room:
    def __init__(self, pack: Path, device: str, token_cache: str | None = None):
        z = np.load(pack / "pack.npz")
        self.pack, self.vid, self.device = pack, pack.name, device
        self.meta = json.loads((pack / "meta.json").read_text())
        t = lambda a: torch.from_numpy(np.asarray(a, dtype=np.float32)).to(device)
        self.names = z["names"]
        self.P = len(self.names)
        self.R, self.C, self.intr = t(z["R_c2w"]), t(z["C"]), t(z["intr"])
        self.occ, self.free = z["occ"], z["free"]
        self.X = t(np.concatenate([self.occ, self.free]))
        self.y = t(np.r_[np.ones(len(self.occ)), np.zeros(len(self.free))])
        self.occ_vis = (z["occ_vis_ptr"], z["occ_vis_idx"])
        self.free_vis = (z["free_vis_ptr"], z["free_vis_idx"])
        self.tokens = None
        if token_cache:
            self.tokens = np.load(pack / f"feats_{token_cache}.npy", mmap_mode="r")  # fp16, read from disk per call

    def views(self, S) -> Views:
        S = np.asarray(S, dtype=np.int64)
        St = torch.from_numpy(S).to(self.device)
        tok = torch.from_numpy(np.ascontiguousarray(self.tokens[np.sort(S)][np.argsort(np.argsort(S))])).to(self.device)             if self.tokens is not None else None
        return Views(tok, self.R[St], self.C[St], self.intr[St], S, self.pack)

    def observed(self, S):
        """Boolean masks: occ voxels seen by views S, free voxels observed empty by views S."""
        def union(ptr_idx, n):
            ptr, idx = ptr_idx
            m = np.zeros(n, bool)
            for i in S:
                m[idx[ptr[i]:ptr[i + 1]]] = True
            return m
        return union(self.occ_vis, len(self.occ)), union(self.free_vis, len(self.free))

    def observed_counts(self, S):
        """Counts (N_occ,), (N_free,): in how many of the views S each occ voxel was seen as a surface /
        each free voxel was seen as empty (true depth)."""
        def count(ptr_idx, n):
            ptr, idx = ptr_idx
            parts = [idx[ptr[i]:ptr[i + 1]] for i in S]
            return np.bincount(np.concatenate(parts), minlength=n) if parts else np.zeros(n, np.int64)
        return count(self.occ_vis, len(self.occ)), count(self.free_vis, len(self.free))


def room_views(v: dict, b: int, k: int) -> Views:
    """The first k views of room b of a collated training batch (dict of R, C, intr tensors)."""
    return Views(None, v["R"][b, :k], v["C"][b, :k], v["intr"][b, :k], np.arange(k))
