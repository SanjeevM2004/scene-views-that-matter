"""End-to-end prep on a fake scan written in the documented ARKitScenes format."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from make_synthetic import camera  # noqa: E402
import prep_arkitscenes as prep  # noqa: E402
from extract_features import ScanImages  # noqa: E402


def make_fake_scan(root: Path, vid="41069021", n=60, roll_deg=90):
    sdir = root / "Training" / vid
    fdir = sdir / f"{vid}_frames"
    (fdir / "lowres_wide").mkdir(parents=True)
    (fdir / "lowres_wide_intrinsics").mkdir()
    rng = np.random.default_rng(0)
    lines = []
    roll = Rotation.from_euler("z", roll_deg, degrees=True).as_matrix()   # sensor held sideways
    for i in range(n):
        ts = 1000.0 + 0.1 * i
        pos = np.array([*rng.uniform(0, 4, 2), 1.4])
        yaw = np.arctan2(2 - pos[1], 2 - pos[0]) + rng.normal(0, 0.3)   # face the furniture
        T = camera(pos, yaw)
        T[:3, :3] = T[:3, :3] @ roll
        w2c = np.linalg.inv(T)
        rv = Rotation.from_matrix(w2c[:3, :3]).as_rotvec()
        lines.append(f"{ts:.3f} {rv[0]} {rv[1]} {rv[2]} {w2c[0,3]} {w2c[1,3]} {w2c[2,3]}")
        name = f"{vid}_{ts:.3f}"
        Image.fromarray(rng.integers(0, 255, (192, 256, 3), dtype=np.uint8)).save(
            fdir / "lowres_wide" / f"{name}.png")
        (fdir / "lowres_wide_intrinsics" / f"{name}.pincam").write_text("256 192 211 211 128 96")
    (fdir / "lowres_wide.traj").write_text("\n".join(lines))
    def obj(label, c, size):
        axes = [1, 0, 0, 0, 1, 0, 0, 0, 1]
        # `obb` is a decoy in another frame and unit (as in the real files); prep must read obbAligned
        return {"label": label, "segments": {"obb": {"centroid": [9000, 9000, 9000], "axesLengths": [1, 1, 1],
                                                     "normalizedAxes": axes},
                                             "obbAligned": {"centroid": c, "axesLengths": size, "normalizedAxes": axes}}}

    ann = {"data": [obj("chair", [2, 2, 0.5], [0.5, 0.5, 1]), obj("table", [1, 3, 0.4], [1, 1, 0.8]),
                    obj("plant", [3, 1, 0.4], [0.3, 0.3, 0.8])]}
    (sdir / f"{vid}_3dod_annotation.json").write_text(json.dumps(ann))
    return vid


def test_prep_fake_scan(tmp_path):
    vid = make_fake_scan(tmp_path)
    args = argparse.Namespace(root=tmp_path, camera_convention="opencv", up_axis="auto",
                              n_views=32, fps_alpha=1.0, ts_tol=0.05, box_scale=1.0)
    scans = prep.find_scans(tmp_path)
    assert scans == [(vid, "Training", tmp_path / "Training" / vid)]
    rec = prep.process_scan(scans[0], args, {})
    assert "error" not in rec, rec
    assert rec["up_axis"] == "+z"
    assert rec["rot_k"] in (1, 3) and rec["rot_k_agreement"] == 1.0
    assert len(rec["frames"]) == 32 and len(set(rec["frames"])) == 32
    from mvfp import CLASSES
    assert rec["counts"][CLASSES.index("chair")] == 1 and rec["unknown_labels"] == ["plant"]
    # stored poses are upright: world up maps to image up (-y)
    for T in np.array(rec["poses"]):
        assert (T[:3, :3].T @ [0, 0, 1])[1] < -0.9
    # images load upright as portrait 168x224 after rot90 (uint8 NHWC)
    x, _ = ScanImages([rec], tmp_path, 224)[0]
    assert x.shape == (32, 224, 168, 3) and x.dtype == torch.uint8
    # packed copy (CPU pack step) is identical to decoding the PNGs
    from extract_features import _pack_one
    pack_args = argparse.Namespace(image_root=tmp_path, long_side=224, pack_dir=tmp_path / "packed")
    pack_args.pack_dir.mkdir()
    _pack_one((0, rec, pack_args))
    xp, _ = ScanImages([rec], tmp_path, 224, pack_args.pack_dir)[0]
    assert torch.equal(x, xp)
    frac = prep.inspect(scans, args, {})[vid]
    assert frac["opencv"] > frac["opengl"] + 0.2, frac   # diagnostic picks the true convention
