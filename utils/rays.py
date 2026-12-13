"""Camera rays of a token grid: where each patch of each view looks, in world coordinates.

  patch_rays(R, C, intr, grid, center)  ->  (..., Gh*Gw, 9)  per patch: [d, c, c x d]
     d       unit ray direction through the patch centre (world)
     c       camera centre relative to `center` (e.g. the mean camera of the room, so the code does not
             depend on where the room sits in world coordinates)
     c x d   Pluecker moment: together with d it pins down the ray as a line in 3D

Only camera poses and intrinsics are used (models may use these; they never see depth or labels).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from utils.arkit import LOWRES_HW


def patch_rays(R: torch.Tensor, C: torch.Tensor, intr: torch.Tensor, grid: tuple[int, int],
               center: torch.Tensor | None = None, hw=LOWRES_HW) -> torch.Tensor:
    """R (..., 3, 3) camera-to-world, C (..., 3), intr (..., 4) -> (..., Gh*Gw, 9)."""
    Gh, Gw = grid
    H, W = hw
    dev = R.device
    v = (torch.arange(Gh, device=dev) + 0.5) * H / Gh - 0.5          # patch-centre pixel rows
    u = (torch.arange(Gw, device=dev) + 0.5) * W / Gw - 0.5          # patch-centre pixel cols
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    uu, vv = uu.flatten(), vv.flatten()                              # (G,)
    fx, fy, cx, cy = (intr[..., i, None] for i in range(4))          # (..., 1)
    d_cam = torch.stack([(uu - cx) / fx, (vv - cy) / fy, torch.ones_like(uu - cx)], -1)   # (..., G, 3)
    d = F.normalize(torch.einsum("...ij,...gj->...gi", R, d_cam), dim=-1)
    c = C if center is None else C - center
    c = c[..., None, :].expand_as(d)
    return torch.cat([d, c, torch.cross(c, d, dim=-1)], -1)


def sample_ray_points(R: torch.Tensor, C: torch.Tensor, intr: torch.Tensor, n: int, dmin: float = 0.3,
                      dmax: float = 5.0, generator: torch.Generator | None = None, hw=LOWRES_HW) -> torch.Tensor:
    """n random 3D points on the camera rays of the given views (P, ...): random view, random pixel, random
    depth z in [dmin, dmax]. Uses poses only (no depth), so it covers the space the views looked through."""
    H, W = hw
    dev = R.device
    g = generator
    i = torch.randint(len(R), (n,), device=dev, generator=g)
    u = torch.rand(n, device=dev, generator=g) * W - 0.5
    v = torch.rand(n, device=dev, generator=g) * H - 0.5
    z = dmin + torch.rand(n, device=dev, generator=g) * (dmax - dmin)
    fx, fy, cx, cy = (intr[i, j] for j in range(4))
    q = torch.stack([(u - cx) / fx * z, (v - cy) / fy * z, z], -1)          # camera coordinates
    return C[i] + torch.einsum("nij,nj->ni", R[i], q)
