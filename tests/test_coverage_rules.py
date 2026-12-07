import json
import sys

import numpy as np
import pytest
from PIL import Image

from conditioning import coverage_rules
from conditioning.data import (
    ALPHAS,
    KS,
    SELECTORS,
    TASKS,
    digest,
    write_json,
    write_rows,
)


def test_empty_and_tied_bands_fall_back_to_fixed():
    scores = np.array([[0.0, 1.0, 1.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.0, 0.0]])
    fit = coverage_rules.fit_rule(np.array([0.5, 0.5]), scores, [0.5, 0.5])
    assert fit == (1, [1, 1, 1], [2, 0, 0])
    assert coverage_rules.fit_rule(np.array([np.nan, np.nan]), scores, []) is None


def test_depth_curves_and_heldout_replay(tmp_path, monkeypatch):
    # For each split, one room repeats a view and one sees disjoint surfaces.
    # Share a raw pixel grid, varying only the camera translations across views.
    frames = [f"rgb/lowres_wide/{i}.png" for i in range(32)]
    depth = tmp_path / "rgb/lowres_depth"
    intrinsics = tmp_path / "rgb/lowres_wide_intrinsics"
    depth.mkdir(parents=True)
    intrinsics.mkdir()
    for i in range(32):
        Image.fromarray(np.array([[1000]], dtype=np.uint16)).save(depth / f"{i}.png")
        (intrinsics / f"{i}.pincam").write_text("1 1 1 1 0 0")
    manifest = []
    for scan in range(6):
        poses = np.tile(np.eye(4), (32, 1, 1))
        if scan % 2:
            poses[:, 0, 3] = np.arange(32)
        manifest.append({"frames": frames, "poses": poses.tolist(), "rot_k": 0})
    manifest_path = tmp_path / "manifest.jsonl"
    write_rows(manifest_path, manifest)
    folder = tmp_path / "primary/seed0/predictions"
    folder.mkdir(parents=True)
    files = {}
    for si, split in enumerate(coverage_rules.SPLITS):
        rows = []
        for scan in range(2 * si, 2 * si + 2):
            for t in TASKS:
                for sel in SELECTORS:
                    for k in KS:
                        for a in ALPHAS:
                            score = float(a == (0.75 if scan % 2 else 0.25))
                            rows.append(
                                {
                                    "qid": f"{scan}-{t}",
                                    "room": str(scan),
                                    "scan": scan,
                                    "type": t,
                                    "target": 1,
                                    "split": split,
                                    "mode": "mix",
                                    "control": "true",
                                    "output_length": 8,
                                    "checkpoint": "toy",
                                    "seed": 0,
                                    "selector": sel,
                                    "k": k,
                                    "alpha": a,
                                    "visual_scan": scan,
                                    "views": list(range(k)),
                                    "score": score,
                                    "prediction": 1,
                                    "similarity": 1,
                                    "min_norm": 1,
                                }
                            )
        files[split] = folder / f"{split}-true.jsonl"
        write_rows(files[split], rows)
        write_json(
            files[split].with_suffix(".json"),
            {
                "config": {"seed": 0},
                "checkpoint": "toy",
                "provenance": {"manifest_sha": digest(manifest_path)},
            },
        )
    out = tmp_path / "coverage.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "coverage_rules",
            "--root",
            str(tmp_path),
            "--manifest",
            str(manifest_path),
            "--primary",
            str(tmp_path / "primary"),
            "--out",
            str(out),
            "--bootstrap",
            "20",
        ],
    )
    coverage_rules.main()
    result = json.loads(out.read_text())
    assert len(result["rules"]) == 30
    assert len(result["evaluations"]) == 60
    assert all(r["band_alphas"] == [0.25, 0.25, 0.75] for r in result["rules"])
    assert all(r["gain_points"] == 50 for r in result["five_task_gains"])
    bands = result["evaluations"][0]["bands"]
    assert [r["mean_equivalent_views"] for r in bands] == [1, 2]
    assert all(len(r["score_by_alpha"]) == 5 for r in bands)
    with monkeypatch.context() as patch:
        patch.setattr(sys, "argv", [*sys.argv, "--geometry", "distinct-voxels"])
        coverage_rules.main()
        extent = json.loads(out.read_text())
        assert extent["geometry_measure"] == "distinct-voxels"
        assert [b["mean_distinct_surface_voxels"] for b in extent["evaluations"][0]["bands"]] == [1, 2]
    # Reversing all test outcomes must reverse the gain and leave every choice intact.
    test = [json.loads(line) for line in files["test"].read_text().splitlines()]
    for r in test:
        r["score"] = 1 - r["score"]
    write_rows(files["test"], test)
    coverage_rules.main()
    second = json.loads(out.read_text())
    assert result["rules"] == second["rules"]
    assert all(r["gain_points"] == -50 for r in second["five_task_gains"] if r["split"] == "test")
    for r in test:
        r["room"] = "0"
    write_rows(files["test"], test)
    with pytest.raises(ValueError, match="Overlapping rooms"):
        coverage_rules.main()
