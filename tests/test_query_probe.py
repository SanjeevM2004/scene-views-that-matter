"""Query probes (object location, new-view visibility) on the synthetic store (run on HPC: pytest tests/test_query_probe.py)."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def test_split_error_along_and_across():
    import train_query_probe as tq
    cam = torch.zeros(1, 2, 3)
    tgt = torch.tensor([[[2.0, 0, 0], [0, 3.0, 0]]])
    pred = tgt + torch.tensor([[[0.5, 0, 0], [0.4, 0, 0]]])     # 1st: along the ray, 2nd: across it
    err, along, across = tq.split_error(pred, tgt, cam)
    assert torch.allclose(along, torch.tensor([[0.5, 0.0]]), atol=1e-6)
    assert torch.allclose(across, torch.tensor([[0.0, 0.4]]), atol=1e-6)
    assert torch.allclose(err, torch.tensor([[0.5, 0.4]]), atol=1e-6)


def test_to_frame_matches_normalize_poses():
    import train_query_probe as tq
    from mvfp.poses import normalize_poses, reference_frame
    g = torch.Generator().manual_seed(0)
    P = torch.eye(4).repeat(2, 3, 1, 1)
    P[..., :3, 3] = torch.rand(2, 3, 3, generator=g) * 4
    W = reference_frame(P)
    pts = P[:, :, :3, 3]
    assert torch.allclose(tq.to_frame(W, pts), normalize_poses(P)[..., :3, 3], atol=1e-5)


def fake_boxes(feats_dir, rng):
    counts = np.load(feats_dir / "counts.npy")
    n, V = counts.shape[0], np.load(feats_dir / "poses.npy").shape[1]
    M = int(counts.sum(1).max())
    cls = np.full((n, M), -1, np.int16)
    cent = np.zeros((n, M, 3), np.float32)
    for i in range(n):
        c = np.repeat(np.arange(counts.shape[1]), counts[i])
        cls[i, :len(c)] = c
        cent[i, :len(c)] = rng.uniform(0, 6, (len(c), 3))
    ivis = rng.random((n, V, M)) < 0.3
    np.savez(feats_dir / "boxes.npz", cls=cls, cent=cent, size=np.ones((n, M, 3), np.float32), ivis=ivis)


def test_query_probe_end_to_end(tmp_path, monkeypatch):
    import make_synthetic
    import train_query_probe as tq
    feats = tmp_path / "feats"
    monkeypatch.setattr(sys, "argv", ["x", "--out", str(feats), "--n-scans", "60", "--dim", "32"])
    make_synthetic.main()
    fake_boxes(feats, np.random.default_rng(0))
    cfg = yaml.safe_load((ROOT / "configs/exp1.yaml").read_text())
    cfg.update(features_dir=str(feats), device="cpu")
    cfg["model"].update(feat_dim=32, d=32, heads=4, enc_layers=1)
    cfg["probe"].update(ks=[2, 4], epochs=2, eval_reps=1, batch_size=16)
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    for task in ("loc", "vis"):
        for mode in ("raw", "raw+pose", "pose", "untrained"):
            out = tmp_path / f"query_{task}_{mode}.json"
            monkeypatch.setattr(sys, "argv", ["x", "--config", str(cfg_path), "--task", task, "--mode", mode,
                                              "--seed", "0", "--out", str(out)])
            tq.main()
            rows = json.loads(out.read_text())["rows"]
            assert [r["k"] for r in rows] == [2, 4]
            if task == "loc":
                a = rows[0]["all"]
                assert a["n"] > 0 and np.isfinite(a["mean_err"]) and a["along"] <= a["mean_err"] + 1e-6
            else:
                assert 0 <= rows[0]["auc_present"] <= 1


def test_box_labels_do_not_overwrite_features(tmp_path, monkeypatch):
    import make_synthetic
    import train_query_probe as tq
    from mvfp.data import FeatureStore
    feats = tmp_path / "feats"
    monkeypatch.setattr(sys, "argv", ["x", "--out", str(feats), "--n-scans", "20", "--dim", "32"])
    make_synthetic.main()
    fake_boxes(feats, np.random.default_rng(1))
    store = FeatureStore(str(feats))
    qv = tq.QueryViews(store, np.arange(20), "cpu", np.load(feats / "counts.npy"), dict(np.load(feats / "boxes.npz")))
    b = qv.gather(torch.tensor([3]), torch.tensor([[0, 31]]))
    assert torch.allclose(b["feats"][0, 1], torch.from_numpy(np.asarray(store.cls[3, 31], np.float32)), atol=1e-2)
    assert b["cls"].shape[1] == np.load(feats / "boxes.npz")["cls"].shape[1]
