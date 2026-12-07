from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from conditioning.coverage import frame_voxels
from conditioning.data import StudyData, prepare, write_rows
from conditioning.model import AnswerModel, WeightGate, loss_for
from conditioning.report import effects
from conditioning.run import numeric_scores
from conditioning.smoke import create
from svs.data import read_jsonl


@pytest.fixture(scope="module")
def study_data(tmp_path_factory):
    root = tmp_path_factory.mktemp("conditioning") / "input"
    create(root)
    return StudyData(root / "study", root / "manifest.jsonl", root / "siglip")


def test_metric_boundaries():
    assert numeric_scores(11, 10)[0] == 0.8
    assert numeric_scores(1.1, 1)[0] == 0.8
    assert numeric_scores(15, 10) == (0.0, 0.1)
    assert numeric_scores(None, 10) == (0.0, 0.0)
    assert numeric_scores(3, 0) == (0.0, 0.0)


def test_independence_and_nested_views(study_data):
    d = study_data
    rows = d.splits["test"][:2]
    for k in (2, 4, 8):
        fps = d.views(rows[0]["scan"], rows[0]["qid"], "fps", k)
        assert fps == list(range(k))
        assert set(d.views(rows[0]["scan"], rows[0]["qid"], "mmr", k)) <= set(
            d.views(rows[0]["scan"], rows[0]["qid"], "mmr", 8)
        )
    b, ids = d.batch(rows, ["mmr"] * 2, [4, 8], [0, 1], "cpu")
    changed, other = d.batch(rows, ["mmr"] * 2, [4, 8], [0, 1], "cpu", "wrong_guidance")
    assert ids[:2] == other[:2]
    assert torch.equal(b["text"], changed["text"])
    assert not torch.equal(b["guide"], changed["guide"])
    assert torch.allclose(b["pose"][:, 0, :3], torch.zeros(2, 3))
    assert not b["valid"].any()  # numeric targets have no options
    model = AnswerModel(d.dim, width=32).eval()
    with torch.no_grad():
        before = model(b)[0]
        after = model(changed)[0]
        torch.testing.assert_close(before[0], after[0])
        assert not torch.equal(before[1], after[1])
        b["grid"][0, 4:] = 100.0
        torch.testing.assert_close(before[0], model(b)[0][0])


def test_gate_only_gradients_and_visual_values(study_data):
    d = study_data
    rows = [next(q for q in d.rows if q["task"] == i) for i in range(5)]
    b, _ = d.batch(rows, ["fps"] * 5, [4] * 5, [0.5] * 5, "cpu")
    model = AnswerModel(d.dim, width=16).requires_grad_(False)
    gate = WeightGate(d.dim, 16)
    loss_for(model(b, gate), b).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in gate.parameters())
    assert all(p.grad is None for p in model.parameters())
    # Constant visual values force identical global and guided summaries.
    with torch.no_grad():
        model.position.zero_()
        b["grid"].zero_()
        b["pose"].zero_()
        torch.testing.assert_close(model(b)[2]["similarity"], torch.ones(5))


def test_interaction_sign_and_budget_contrast():
    means = np.zeros((2, 3, 5))
    means[0, :, -1] = [3, 2, 1]
    means[1, :, -1] = [2, 4, 5]
    np.testing.assert_allclose(effects(means), [-1, 2, 4, 5])


def test_room_leakage_rejected(tmp_path):
    root = tmp_path / "input"
    create(root)
    manifest = read_jsonl(root / "manifest.jsonl")
    manifest[-1]["location_id"] = manifest[0]["location_id"]
    write_rows(root / "manifest.jsonl", manifest)
    with pytest.raises(ValueError, match="physical location"):
        prepare(
            SimpleNamespace(
                manifest=root / "manifest.jsonl",
                vica=root / "vica.jsonl",
                vsi=root / "vsi.jsonl",
                split_seed=0,
                out=root / "audit",
                revisions="synthetic",
            )
        )


def test_surface_voxel_union(tmp_path):
    for name in ("lowres_depth", "lowres_wide_intrinsics"):
        (tmp_path / name).mkdir()
    img = Image.fromarray(np.full((2, 2), 1000, dtype=np.uint16))
    img.save(tmp_path / "lowres_depth/p.png")
    (tmp_path / "lowres_wide_intrinsics/p.pincam").write_text("2 2 1 1 0 0")
    scene = {"frames": ["lowres_wide/p.png"], "poses": [np.eye(4)], "rot_k": 0}
    one = frame_voxels(tmp_path, scene, 0, 0.1)
    assert len(one) == 4
    assert len(one | one) / (len(one) + len(one)) == 0.5
