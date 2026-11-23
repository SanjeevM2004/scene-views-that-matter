import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mvfp.model import AttentiveProbe, MultiViewPredictor  # noqa: E402
from mvfp.poses import normalize_poses, rotate_camera, upright_k  # noqa: E402
from prep_arkitscenes import align_up, farthest_point, visible  # noqa: E402
from make_synthetic import camera  # noqa: E402


def random_poses(B, N, seed=0):
    g = torch.Generator().manual_seed(seed)
    T = torch.eye(4).repeat(B, N, 1, 1)
    yaw = torch.rand(B, N, generator=g) * 6.28
    for b in range(B):
        for n in range(N):
            T[b, n] = torch.from_numpy(camera(np.random.default_rng(b * 100 + n).uniform(0, 5, 3),
                                              float(yaw[b, n]))).float()
    return T


def test_normalization_invariant_to_world_yaw_and_shift():
    P = random_poses(2, 10)
    G = torch.eye(4)
    G[:3, :3] = torch.from_numpy(Rotation.from_euler("z", 1.1).as_matrix()).float()
    G[:3, 3] = torch.tensor([3.0, -2.0, 0.5])
    a = normalize_poses(P[:, :4], P[:, 4:])
    b = normalize_poses(G @ P[:, :4], G @ P[:, 4:])
    for x, y in zip(a, b):
        assert torch.allclose(x, y, atol=1e-4)


def test_reference_frame_uses_only_context():
    P = random_poses(1, 10)
    ctx1, tgt1 = normalize_poses(P[:, :4], P[:, 4:])
    P2 = P.clone()
    P2[:, 4:, :3, 3] += 10.0          # move targets only
    ctx2, _ = normalize_poses(P2[:, :4], P2[:, 4:])
    assert torch.allclose(ctx1, ctx2)


@pytest.mark.parametrize("k", [2, 4, 8, 16])
def test_shapes_any_k(k):
    m = MultiViewPredictor(enc_layers=1, pred_layers=1)
    P = random_poses(3, 16)
    f = torch.randn(3, 16, 768)
    t = max(1, 16 - k)
    pred, z = m(f[:, :k], P[:, :k], P[:, -t:])
    assert pred.shape == (3, t, 768) and z.shape == (3, 8, 384)
    assert AttentiveProbe(384, 17)(z).shape == (3, 17)
    assert AttentiveProbe(768, 17)(f[:, :k]).shape == (3, 17)


def test_targets_predicted_independently():
    m = MultiViewPredictor(enc_layers=1, pred_layers=2).eval()
    P = random_poses(2, 12)
    f = torch.randn(2, 12, 768)
    full, _ = m(f[:, :4], P[:, :4], P[:, 4:])
    part, _ = m(f[:, :4], P[:, :4], P[:, 4:6])
    assert torch.allclose(full[:, :2], part, atol=1e-5)


def test_gradients_reach_encoder():
    m = MultiViewPredictor(enc_layers=1, pred_layers=1)
    P = random_poses(2, 8)
    f = torch.randn(2, 8, 768)
    pred, _ = m(f[:, :3], P[:, :3], P[:, 3:])
    pred.square().mean().backward()
    assert m.latents.grad is not None and m.in_proj.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("roll_deg", [0, 90, 180, -90, 80, -100])
def test_upright_rotation(roll_deg):
    """Whatever the sensor roll, rotating by upright_k makes world-up image-up."""
    T = camera(np.zeros(3), 0.3)
    R_roll = Rotation.from_euler("z", roll_deg, degrees=True).as_matrix()   # roll about optical axis
    T[:3, :3] = T[:3, :3] @ R_roll
    k = upright_k(T[:3, :3])
    up_cam_new = rotate_camera(T, k)[:3, :3].T @ np.array([0, 0, 1.0])
    assert up_cam_new[1] < -0.9, (k, up_cam_new)            # world up -> image up (-y)


def test_rot90_pixel_convention_matches_camera_rotation():
    """A 3D point projected then np.rot90'd lands where the rotated camera projects it."""
    w, h, f = 8, 6, 5.0
    T = camera(np.zeros(3), 0.0)
    p_world = np.array([4.0, -0.7, 0.4])                    # in front, right of centre, above
    def project(T_, W, H):
        pc = T_[:3, :3].T @ (p_world - T_[:3, 3])
        return f * pc[0] / pc[2] + (W - 1) / 2, f * pc[1] / pc[2] + (H - 1) / 2
    u, v = project(T, w, h)
    for k in range(4):
        img = np.zeros((h, w))
        img[int(round(v)), int(round(u))] = 1
        rot = np.rot90(img, k)
        vr, ur = np.argwhere(rot == 1)[0]
        H2, W2 = rot.shape
        u2, v2 = project(rotate_camera(T, k), W2, H2)
        assert abs(u2 - ur) < 0.6 and abs(v2 - vr) < 0.6, (k, (u2, v2), (ur, vr))


def test_align_up_is_proper_rotation():
    for axis in "xyz":
        for sign in (1.0, -1.0):
            R = align_up(axis, sign)
            up = np.zeros(3)
            up["xyz".index(axis)] = sign
            assert np.allclose(R @ up, [0, 0, 1], atol=1e-8)
            assert np.isclose(np.linalg.det(R), 1.0)


def test_farthest_point_distinct():
    rng = np.random.default_rng(0)
    P = np.stack([camera(rng.uniform(0, 5, 3), rng.uniform(-3, 3)) for _ in range(100)])
    sel = farthest_point(P, 32)
    assert len(set(sel)) == 32


def test_visibility_front_vs_behind():
    T = camera(np.zeros(3), 0.0)                       # looking along +x
    intr = (256, 192, 200.0, 200.0, 128.0, 96.0)
    front = np.tile([[3.0, 0.0, 0.0]], (9, 1))[None]
    behind = np.tile([[-3.0, 0.0, 0.0]], (9, 1))[None]
    assert visible(front, T, intr)[0] and not visible(behind, T, intr)[0]
