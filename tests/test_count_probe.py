"""Counting probe plumbing on the synthetic feature store (run on HPC: pytest tests/test_count_probe.py)."""
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def test_count_metrics():
    import train_count_probe as tcp
    true = np.array([[0, 2, 1], [3, 0, 1]], float)
    pred = np.array([[0.4, 2.2, 2.0], [1.0, 0.0, 1.4]])
    seen = np.array([[True, True, False], [True, True, True]])
    m = tcp.count_metrics(pred, true, seen)
    assert m["n_present"] == 4
    assert np.isclose(m["mae_present"], (0.2 + 1.0 + 2.0 + 0.4) / 4)
    assert np.isclose(m["acc_present"], 2 / 4)                       # 2.2 -> 2 ok, 1.4 -> 1 ok
    assert m["n_present_unseen"] == 1 and np.isclose(m["mae_present_unseen"], 1.0)


def test_count_probe_end_to_end(tmp_path, monkeypatch):
    import make_synthetic
    import train_count_probe as tcp
    feats = tmp_path / "feats"
    monkeypatch.setattr(sys, "argv", ["x", "--out", str(feats), "--n-scans", "60", "--dim", "32"])
    make_synthetic.main()
    n, v = np.load(feats / "cls.npy").shape[:2]
    np.save(feats / "patch2x2.npy", np.random.default_rng(0).normal(size=(n, v, 4, 32)).astype(np.float16))
    cfg = yaml.safe_load((ROOT / "configs/exp1.yaml").read_text())
    cfg.update(features_dir=str(feats), device="cpu")
    cfg["model"].update(feat_dim=32, d=32, heads=4, enc_layers=1)
    cfg["probe"].update(ks=[2, 4], epochs=2, eval_reps=1, batch_size=16)
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    for mode in ("mean", "raw", "raw2x2", "untrained", "raw+untrained"):
        out = tmp_path / f"count_{mode}.json"
        monkeypatch.setattr(sys, "argv", ["x", "--config", str(cfg_path), "--mode", mode, "--seed", "0", "--out", str(out)])
        tcp.main()
        rows = json.loads(out.read_text())["rows"]
        assert [r["k"] for r in rows] == [2, 4]
        assert all(np.isfinite(r["mae_present"]) and 0 <= r["acc_present"] <= 1 for r in rows)
    # the same test subsets for every mode: identical number of present (scan, class) pairs
    n_present = {json.loads((tmp_path / f"count_{m}.json").read_text())["rows"][0]["n_present"]
                 for m in ("mean", "raw", "raw2x2")}
    assert len(n_present) == 1
