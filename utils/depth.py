"""Depth targets for training a depth head on the token grid (TRAINING ONLY: models never get depth as input).

  BINS                      32 log-spaced depth bin centres, 0.25 .. 8 m
  depth_hist(pack, grid)    (P, 32, Gh, Gw) float16: for every pool frame and token patch, the share of the
                            patch's valid depth pixels in each bin (all zeros if < 20% of pixels are valid).
                            Cached as <pack>/depth_hist32_<Gh>x<Gw>.npy

Depth PNGs are uint16 millimetres in sensor orientation, aligned with the intrinsics and the token grid.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

BINS = np.exp(np.linspace(np.log(0.25), np.log(8.0), 32)).astype(np.float32)
LOG_STEP = float(np.log(BINS[1] / BINS[0]))


def sensor_depth(pack: Path) -> np.ndarray:
    """(P, H, W) float32 metres, sensor orientation (0 = no measurement)."""
    names = np.load(pack / "pack.npz")["names"]
    return np.stack([np.asarray(Image.open(pack / "depth" / str(n))).astype(np.float32) / 1000.0 for n in names])


def depth_hist(pack: Path, grid: tuple[int, int] = (14, 18), min_valid: float = 0.2, cache: bool = True) -> np.ndarray:
    """Sensor-depth histograms per patch. cache=False: compute in memory, write nothing into the pack."""
    Gh, Gw = grid
    f = pack / f"depth_hist32_{Gh}x{Gw}.npy"
    if f.exists():
        return np.load(f)
    out = hist_from_depth(sensor_depth(pack), grid, min_valid)
    if cache:
        np.save(f, out)
    return out


def hist_from_depth(depth: np.ndarray, grid: tuple[int, int] = (14, 18), min_valid: float = 0.2) -> np.ndarray:
    """(P, H, W) metric depth maps (0 = invalid) -> (P, 32, Gh, Gw) float16 per-patch bin shares."""
    Gh, Gw = grid
    lb = np.log(BINS)
    out = np.zeros((len(depth), len(BINS), Gh, Gw), np.float16)
    for i, d in enumerate(depth):
        H, W = d.shape
        rows = (np.arange(H) * Gh // H)[:, None].repeat(W, 1)
        cols = (np.arange(W) * Gw // W)[None, :].repeat(H, 0)
        ok = d > 0
        b = np.clip(np.round((np.log(np.maximum(d, 1e-3)) - lb[0]) / LOG_STEP), 0, len(BINS) - 1).astype(int)
        cnt = np.zeros((len(BINS), Gh, Gw), np.float32)
        np.add.at(cnt, (b[ok], rows[ok], cols[ok]), 1)
        tot = np.zeros((Gh, Gw), np.float32)
        np.add.at(tot, (rows, cols), 1)
        valid = cnt.sum(0) >= min_valid * tot
        out[i] = np.where(valid, cnt / np.maximum(cnt.sum(0), 1), 0)
    return out


def carve(dprob, views, X, log_bins):
    """Space carving with a depth DISTRIBUTION per patch (no learned weights).
    dprob (k, NB, Gh, Gw); X (N, 3). For each view that sees x, with z = x's depth in that camera:
      surface = P(ray stops at ~z)   free = P(ray stops beyond z)   hidden = P(ray stops before z)
    summed over views -> geo (N, 4) = [log1p S, log1p F, log1p H] / log 101 and surface share; also n, S, F."""
    import math
    import torch
    from utils.sampling import sample_maps
    p, valid, z = sample_maps(dprob, views, X)                     # (k,N,NB), (k,N), (k,N)
    d = log_bins - z.clamp(min=0.05).log()[..., None]              # > 0: the surface is beyond x
    sig = LOG_STEP
    surf = (p * torch.exp(-0.5 * (d / sig) ** 2)).sum(-1)
    free = (p * torch.sigmoid((d - 2 * sig) / (0.5 * sig))).sum(-1)
    hid = (p * torch.sigmoid((-d - 2 * sig) / (0.5 * sig))).sum(-1)
    v = valid.float()
    S, Fr, Hd, n = (surf * v).sum(0), (free * v).sum(0), (hid * v).sum(0), v.sum(0)
    share = (S + 0.1) / (S + Fr + 0.2)
    geo = torch.stack([torch.log1p(S), torch.log1p(Fr), torch.log1p(Hd)], -1) / math.log(101)
    return torch.cat([geo, share[:, None]], -1), n[:, None], S, Fr
