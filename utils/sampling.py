"""Read view-aligned maps at the pixels where 3D points land (torch, batched over views and points).

  sample_maps(maps, views, X)  ->  feat (k, N, C), valid (k, N), z (k, N)

For every view i and point x: q = R_i^T (x - C_i) (camera coordinates), z = q_z,
u = fx q_x / z + cx, v = fy q_y / z + cy, then bilinear lookup in the (Gh, Gw) map, which spans the
full (H, W) frame. valid = x is in front of the camera (dmin < z < dmax) and inside the frame.
No depth is used: the map describes whatever surface the view sees along that ray.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from utils.arkit import LOWRES_HW
from utils.room import Views


def project_points(views: Views, X: torch.Tensor, hw=LOWRES_HW):
    """(N, 3) world points -> normalised grid coords g (k, N, 2) in [-1, 1], depth z (k, N)."""
    H, W = hw
    q = torch.einsum("knj,kji->kni", X[None] - views.C[:, None], views.R)   # world -> camera
    z = q[..., 2]
    zs = z.clamp(min=1e-3)
    fx, fy, cx, cy = (views.intr[:, i, None] for i in range(4))
    u = fx * q[..., 0] / zs + cx
    v = fy * q[..., 1] / zs + cy
    g = torch.stack([2 * (u + 0.5) / W - 1, 2 * (v + 0.5) / H - 1], -1)
    return g, z


def sample_maps(maps: torch.Tensor, views: Views, X: torch.Tensor, dmin: float = 0.1, dmax: float = 8.0,
                hw=LOWRES_HW):
    """maps (k, C, Gh, Gw) read at the projections of X: feat (k, N, C), valid (k, N) bool, z (k, N)."""
    g, z = project_points(views, X, hw)
    valid = (z > dmin) & (z < dmax) & (g.abs() < 1).all(-1)
    feat = F.grid_sample(maps.float(), g[:, :, None], align_corners=False)   # (k, C, N, 1)
    return feat.squeeze(-1).transpose(1, 2), valid, z
