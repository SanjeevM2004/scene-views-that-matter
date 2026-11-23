"""Camera-pose utilities.

Conventions (enforced by scripts/prep_arkitscenes.py):
  * Poses are camera-to-world 4x4 matrices, OpenCV camera axes
    (x right, y down, z forward).
  * World frame is gravity-aligned with +z up.
"""
import numpy as np
import torch


def pose_to_vec(T: torch.Tensor) -> torch.Tensor:
    """[..., 4, 4] -> [..., 9]: translation (3) + first two rotation columns (6D rotation)."""
    return torch.cat([T[..., :3, 3], T[..., :3, 0], T[..., :3, 1]], dim=-1)


def reference_frame(ctx_poses: torch.Tensor) -> torch.Tensor:
    """World->reference transform built ONLY from context cameras.

    ctx_poses: [B, K, 4, 4]. Origin = mean context camera position.
    Rotation = yaw about +z so the first context camera's horizontal forward
    direction becomes +x. Gravity (+z) is kept.
    Returns [B, 4, 4].
    """
    B = ctx_poses.shape[0]
    origin = ctx_poses[:, :, :3, 3].mean(dim=1)                    # [B, 3]
    fwd = ctx_poses[:, 0, :3, 2]                                     # [B, 3]
    yaw = torch.atan2(fwd[:, 1], fwd[:, 0])                          # [B]
    c, s = torch.cos(-yaw), torch.sin(-yaw)
    R = torch.zeros(B, 3, 3, dtype=ctx_poses.dtype, device=ctx_poses.device)
    R[:, 0, 0], R[:, 0, 1] = c, -s
    R[:, 1, 0], R[:, 1, 1] = s, c
    R[:, 2, 2] = 1.0
    W = torch.eye(4, dtype=ctx_poses.dtype, device=ctx_poses.device).repeat(B, 1, 1)
    W[:, :3, :3] = R
    W[:, :3, 3] = -(R @ origin.unsqueeze(-1)).squeeze(-1)
    return W


def normalize_poses(ctx_poses: torch.Tensor, *others: torch.Tensor):
    """Express context (and any other) poses in the context reference frame."""
    W = reference_frame(ctx_poses).unsqueeze(1)                      # [B, 1, 4, 4]
    out = [W @ ctx_poses] + [W @ p for p in others]
    return out[0] if not others else tuple(out)


# ---------------------------------------------------------------- numpy side

def rot_z90(k: int) -> np.ndarray:
    """Rotation about the camera z axis by k * 90 degrees."""
    k = k % 4
    c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][k]
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def upright_k(R_c2w: np.ndarray, up_world=np.array([0.0, 0.0, 1.0])) -> int:
    """How many 90-degree CCW turns (np.rot90 k) make world-up point to image-up.

    Projects world up into camera coords (OpenCV). Image-up is -y.
    up along +x (image right) -> k=1, +y (down) -> k=2, -x (left) -> k=3.
    """
    u = R_c2w.T @ up_world
    ux, uy = u[0], u[1]
    if abs(uy) >= abs(ux):
        return 0 if uy < 0 else 2
    return 1 if ux > 0 else 3


def rotate_camera(T_c2w: np.ndarray, k: int) -> np.ndarray:
    """Camera pose after the image is rotated with np.rot90(img, k).

    For k=1 (CCW) the new camera axes in old camera coords are
    x' = +y, y' = -x, z' = z, i.e. R_new = R_old @ Rz(90 deg * k).
    """
    T = T_c2w.copy()
    T[:3, :3] = T_c2w[:3, :3] @ rot_z90(k)
    return T
