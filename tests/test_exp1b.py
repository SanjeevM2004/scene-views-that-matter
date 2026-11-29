"""Exp1b step 1 on a synthetic room with exact, ray-cast depth (run on HPC: pytest tests/test_exp1b.py).

The room is a 4 x 4 x 2.8 m box with a 0.8 x 0.8 x 1.2 m block in the middle (an occluder).
Cameras are held sideways (rolled 90 degrees), so rot_k != 0 and the rotation handling is exercised.
"""
import argparse
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from make_synthetic import camera  # noqa: E402
from mvfp.depth import cell_depth, load_scan, reprojection_error, rot_z90, scan_coverage, unrotate_pose  # noqa: E402
from mvfp.poses import rotate_camera, upright_k  # noqa: E402

ROOM = (np.zeros(3), np.array([4.0, 4.0, 2.8]))
BLOCK = (np.array([1.6, 1.6, 0.0]), np.array([2.4, 2.4, 1.2]))
W, H, K = 256, 192, (211.0, 211.0, 128.0, 96.0)


def render_depth(T):
    """z-depth (m) of the first surface for every pixel of a camera inside the room."""
    fx, fy, cx, cy = K
    v, u = np.mgrid[0:H, 0:W]
    d = np.stack([(u - cx) / fx, (v - cy) / fy, np.ones((H, W))], -1).reshape(-1, 3) @ T[:3, :3].T
    d = np.where(np.abs(d) < 1e-12, 1e-12, d)
    o = T[:3, 3]
    t1, t2 = (ROOM[0] - o) / d, (ROOM[1] - o) / d
    t_room = np.maximum(t1, t2).min(1)                       # exit through a wall
    b1, b2 = (BLOCK[0] - o) / d, (BLOCK[1] - o) / d
    t_in, t_out = np.minimum(b1, b2).max(1), np.maximum(b1, b2).min(1)
    hit = (t_out >= t_in) & (t_in > 0)
    t = np.where(hit, np.minimum(t_in, t_room), t_room)      # ray z-component is 1 -> t is z-depth
    return t.reshape(H, W)


def make_scene(root: Path, vid="40000001", n=32, seed=0, fold="Training"):
    rng = np.random.default_rng(seed)
    fdir = root / fold / vid / f"{vid}_frames"
    for sub in ("lowres_wide", "lowres_depth", "confidence", "lowres_wide_intrinsics"):
        (fdir / sub).mkdir(parents=True, exist_ok=True)
    raw, frames = [], []
    while len(raw) < n:
        pos = np.array([*rng.uniform(0.4, 3.6, 2), 1.4])
        if np.all(np.abs(pos[:2] - 2.0) < 0.7):              # not inside / next to the block
            continue
        T = camera(pos, rng.uniform(-np.pi, np.pi))
        T[:3, :3] = T[:3, :3] @ rot_z90(1)                   # sensor held sideways
        raw.append(T)
    k = upright_k(raw[0][:3, :3])
    for i, T in enumerate(raw):
        name = f"{vid}_{1000 + 0.1 * i:.3f}.png"
        mm = np.clip(np.rint(render_depth(T) * 1000), 0, 65535).astype(np.uint16)
        Image.fromarray(mm).save(fdir / "lowres_depth" / name)
        Image.fromarray(np.full((H, W), 2, np.uint8)).save(fdir / "confidence" / name)
        Image.fromarray(rng.integers(0, 255, (H, W, 3), dtype=np.uint8)).save(fdir / "lowres_wide" / name)
        (fdir / "lowres_wide_intrinsics" / name.replace(".png", ".pincam")).write_text("256 192 211 211 128 96")
        frames.append(f"{fold}/{vid}/{vid}_frames/lowres_wide/{name}")
    rec = {"video_id": vid, "frames": frames, "rot_k": int(k),
           "poses": [rotate_camera(T, k).tolist() for T in raw]}
    return rec, raw


def test_unrotate_pose_inverts_rotate_camera():
    T = camera(np.array([1.0, 2.0, 1.4]), 0.7)
    for k in range(4):
        assert np.allclose(unrotate_pose(rotate_camera(T, k), k), T)


def test_load_scan_recovers_raw_poses(tmp_path):
    rec, raw = make_scene(tmp_path)
    assert rec["rot_k"] in (1, 3)
    views = load_scan(rec, tmp_path, dmax=10.0)
    for v, T in zip(views, raw):
        assert np.allclose(v["T"], T) and v["has_conf"] and v["K"] == K


def test_reprojection_exact_and_control_detects_rotation_bug(tmp_path):
    import exp1b_depth_check as chk
    rec, _ = make_scene(tmp_path)
    args = argparse.Namespace(dmax=10.0, min_conf=2, stride=2)
    row, views = chk.check_scan(rec, tmp_path, args)
    assert row["median_err_cm"] < 1.0, row                   # mm + nearest-pixel rounding only
    assert row["ctrl_median_err_cm"] > 10, row               # a rot_k bug is caught
    sheet = chk.overlay_sheet(rec, views, tmp_path, 10.0)
    assert sheet.size[0] == 3 * H                             # upright portrait: 3 panels of width 192


def test_coverage_labels(tmp_path):
    import exp1b_coverage as cov
    rec, _ = make_scene(tmp_path)
    views = load_scan(rec, tmp_path, dmax=10.0)
    # a target that is also a context view sees itself completely
    same = scan_coverage(views, rec["rot_k"], [0], [0, 1], [[np.array([0])]], zmax=10.0)
    assert same["pix"][0, 0, 0, 0] > 0 and same["pix"][0, 0, 0, 1] == 0
    # full pipeline per scan
    args = argparse.Namespace(root=tmp_path, dmax=10.0, min_conf=2, n_targets=8, ks=[2, 4, 8, 16, 24], reps=3,
                              seed=0, stride=2, tol_abs=0.02, tol_rel=0.02, cell_min_valid=0.25)
    r = cov.process(rec, args)
    assert "error" not in r, r
    assert r["grid"] == (8, 6)                                # portrait upright grid, 48 cells
    pix = r["pix"]                                            # [nK, reps, T, 3]
    assert np.all(pix[..., 2] <= pix[..., 1])                 # out-of-view is a subset of unseen
    unseen = pix[..., 1].sum((1, 2)) / pix[..., 0].sum((1, 2))
    assert unseen[0] > unseen[-1] and np.all(np.diff(unseen) <= 0.02), unseen   # falls with K
    assert set(np.unique(r["cells"])) <= {-1, 0, 1}
    # subsets are drawn from the pool only, never the targets
    for ki, k in enumerate(args.ks):
        for s in r["subsets"][ki]:
            s = s[s >= 0]
            assert len(s) == k and not set(s) & set(r["targets"])
    # deterministic: same scan, same split
    assert np.array_equal(cov.make_split(32, 8, [4], 2, 0, rec["video_id"])[0], r["targets"])


def test_cell_depth_is_upright_median(tmp_path):
    rec, _ = make_scene(tmp_path)
    v = load_scan(rec, tmp_path, dmax=10.0)[0]
    cd = cell_depth(v, rec["rot_k"])
    up = np.rot90(v["depth"], rec["rot_k"])
    assert cd.shape == (8, 6)
    assert np.isclose(cd[2, 3], np.median(up[64:96, 96:128]))


def test_fetch_extracts_only_needed_members(tmp_path):
    import exp1b_fetch_depth as fetch
    rec, _ = make_scene(tmp_path / "src")
    vid = rec["video_id"]
    zpath = tmp_path / f"{vid}.zip"
    src = tmp_path / "src" / "Training" / vid / f"{vid}_frames"
    with zipfile.ZipFile(zpath, "w") as zf:
        for sub in ("lowres_depth", "confidence", "lowres_wide"):
            for p in (src / sub).iterdir():
                zf.write(p, f"{vid}/{vid}_frames/{sub}/{p.name}")
        zf.writestr(f"{vid}/{vid}_3dod_mesh.ply", "ply")
    out = tmp_path / "dst"
    found = fetch.extract_members(zpath, rec, out, with_mesh=True)
    assert found == {"depth": 32, "conf": 32, "mesh": 1}
    assert fetch.is_done(rec, out, with_mesh=True)
    assert not (out / "Training" / vid / f"{vid}_frames" / "lowres_wide").exists()   # RGB not re-extracted
    pilot = fetch.select_pilot([rec, {**rec, "video_id": "x", "frames": [f.replace("Training", "Validation") for f in rec["frames"]]}], 1, 1)
    assert [fetch.scan_fold_dir(r) for r in pilot] == ["Training", "Validation"]
    assert json.dumps(pilot)                                  # records stay JSON-serialisable


# ------------------------------------------------------------------ step 2
def ray_hit_zdepth(o, d, R):
    """z-depth (camera frame R) of the first surface along world ray (o, d) in the synthetic room."""
    d = np.where(np.abs(d) < 1e-12, 1e-12, d)
    t_room = np.maximum((ROOM[0] - o) / d, (ROOM[1] - o) / d).min()
    b1, b2 = (BLOCK[0] - o) / d, (BLOCK[1] - o) / d
    t_in, t_out = np.minimum(b1, b2).max(), np.maximum(b1, b2).min()
    t = min(t_in, t_room) if (t_out >= t_in and t_in > 0) else t_room
    return t * (d @ R[:, 2])


def test_cell_rays_match_cell_depth_order(tmp_path):
    import exp1b_extract_patches as ext
    rec, raw = make_scene(tmp_path)
    rays = ext.scan_rays(rec, tmp_path)                                 # [V,48,6]
    assert rays.shape == (32, 48, 6)
    v = load_scan(rec, tmp_path, dmax=10.0)[3]
    cd = cell_depth(v, rec["rot_k"]).reshape(-1)
    z = np.array([ray_hit_zdepth(r[:3], r[3:], raw[3][:3, :3]) for r in rays[3]])
    assert np.allclose(rays[3, :, :3], raw[3][:3, 3])
    rel = np.abs(z - cd) / cd
    assert np.median(rel) < 0.02, np.sort(rel)[-5:]                     # same cell order as the depth labels


def test_probe_shapes_and_reference_frame():
    import torch
    from mvfp.probe3d import RAY_DIM, RayDepthProbe, ray_embed, to_reference
    rays = torch.randn(2, 3, 48, 6)
    assert ray_embed(rays).shape == (2, 3, 48, RAY_DIM)
    T = torch.eye(4).repeat(2, 1, 1)
    assert torch.allclose(to_reference(rays, T), rays)
    T[:, :3, 3] = torch.tensor([1.0, 2.0, 3.0])
    assert torch.allclose(to_reference(rays, T)[..., :3], rays[..., :3] - torch.tensor([1.0, 2.0, 3.0]))
    for use in (True, False):
        m = RayDepthProbe(feat_dim=16, d=32, heads=4, use_feats=use)
        out = m(rays, torch.randn(2, 4, 48, 6), torch.randn(2, 3, 48, 16) if use else None, T)
        assert out.shape == (2, 4, 48)


def test_probe_script_end_to_end(tmp_path, monkeypatch):
    import exp1b_coverage as cov
    import exp1b_extract_patches as ext
    import exp1b_probe as probe
    recs = [make_scene(tmp_path, vid="40000001")[0], make_scene(tmp_path, vid="40000002", seed=1, fold="Validation")[0]]
    man = tmp_path / "pilot.jsonl"
    man.write_text("".join(json.dumps(r) + "\n" for r in recs))
    monkeypatch.setattr(sys, "argv", ["x", "--manifest", str(man), "--root", str(tmp_path), "--out",
                                      str(tmp_path / "cov.npz"), "--workers", "2", "--reps", "2", "--dmax", "10"])
    cov.main()
    fdir = tmp_path / "features"
    fdir.mkdir()
    np.save(fdir / "patches.npy", np.random.default_rng(0).normal(size=(2, 32, 48, 16)).astype(np.float16))
    np.save(fdir / "rays.npy", np.stack([ext.scan_rays(r, tmp_path) for r in recs]))
    (fdir / "meta.json").write_text(json.dumps({"video_ids": [r["video_id"] for r in recs], "grids": [[8, 6], [8, 6]]}))
    for mode in ("prior", "rays", "raw"):
        out = tmp_path / f"probe_{mode}.json"
        monkeypatch.setattr(sys, "argv", ["x", "--features", str(fdir), "--coverage", str(tmp_path / "cov.npz"),
                                          "--manifest", str(man), "--out", str(out), "--mode", mode,
                                          "--steps", "3", "--batch", "2", "--d", "32"])
        probe.main()
        res = json.loads(out.read_text())["results"]
        assert set(res) == {"2", "4", "8", "16", "24"}
        assert res["4"]["all"]["n"] > 0 and 0 <= res["4"]["unseen"]["d1"] <= 1
