"""CPU synthetic tests: python -m unittest eval.test_depth_attention -v."""
from __future__ import annotations

import copy
import json
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from eval.probe import OccupancyProbe, probe_logits
from eval.train_depth_attention import train_batch
from eval.train_geo import depth_loss
from models import get_model
from models.depth_attention import DinoV2DepthAttention
from utils.hidden_targets import (
    HiddenTargetDataset,
    collate_hidden_targets,
    first_observation,
    prefix_plan,
)
from utils.room import Views


class TinyDepthAttention(DinoV2DepthAttention):
    """Smaller evidence grid for fast CPU tests; fusion/queries remain unchanged."""

    def init_state(self, C0):
        state = super().init_state(C0)
        state["G"] = C0.new_zeros(len(C0), 3, 2, 2, 2)
        state["cells"] = C0[:, None].expand(-1, 8, -1).clone()
        return state


def inputs(B=1, K=3):
    torch.manual_seed(7)
    tokens = torch.randn(B, K, 384, 2, 3)
    R = torch.eye(3).repeat(B, K, 1, 1)
    C = torch.zeros(B, K, 3)
    C[:, :, 0] = torch.arange(K) * 0.1
    intr = torch.tensor([200., 200., 127.5, 95.5]).repeat(B, K, 1)
    mask = torch.ones(B, K, dtype=torch.bool)
    hist = F.one_hot(torch.full((B, K, 2, 3), 16), 32).permute(0, 1, 4, 2, 3).float()
    return {"tokens": tokens, "R": R, "C": C, "intr": intr, "mask": mask, "dhist": hist}


def temp_folder():
    approved = Path.home() / "AppData/Local/Temp/opencode"
    return tempfile.TemporaryDirectory(dir=approved if approved.exists() else None)


class DepthAttentionTests(unittest.TestCase):
    def setUp(self):
        self.model = TinyDepthAttention(width=16, latents=4, heads=4, ckpt=None)

    def test_assignment_normalizes_over_slots(self):
        a = self.model.assignments(torch.randn(2, 4, 16), torch.randn(2, 4, 3),
                                   torch.randn(2, 6, 16), torch.randn(2, 6, 3))
        torch.testing.assert_close(a.sum(1), torch.ones(2, 6))

    def test_visual_values_do_not_control_fusion(self):
        x = inputs(K=2)
        changed = copy.deepcopy(self.model)
        with torch.no_grad():
            changed.value.weight.add_(1)
            changed.value.bias.add_(3)
        a, da = self.model.stream(x["tokens"], x["R"], x["C"], x["intr"])
        b, db = changed.stream(x["tokens"], x["R"], x["C"], x["intr"])
        for key in ("Z", "P", "mass", "G"):
            torch.testing.assert_close(a[key], b[key])
        torch.testing.assert_close(torch.stack(da), torch.stack(db))
        self.assertFalse(torch.allclose(a["M"], b["M"]))

    def test_sensor_depth_trains_embeddings(self):
        x = inputs(K=2)
        _, dl = self.model.stream(x["tokens"], x["R"], x["C"], x["intr"])
        ce, _ = depth_loss(torch.stack(dl, 1), x["dhist"], x["mask"])
        ce.backward()
        self.assertGreater(self.model.depth_embed[-1].weight.grad.abs().sum().item(), 0)
        self.assertGreater(self.model.dhead.weight.grad.abs().sum().item(), 0)
        self.assertIsNone(self.model.value.weight.grad)

    def test_padding_does_not_update_state(self):
        x = inputs(K=2)
        one, _ = self.model.stream(x["tokens"][:, :1], x["R"][:, :1], x["C"][:, :1], x["intr"][:, :1])
        padded, _ = self.model.stream(x["tokens"], x["R"], x["C"], x["intr"], torch.tensor([[True, False]]))
        for key in ("M", "Z", "P", "mass", "G"):
            torch.testing.assert_close(one[key], padded[key])

    def test_chunked_stream_matches_full_stream(self):
        x = inputs()
        full, _ = self.model.stream(x["tokens"], x["R"], x["C"], x["intr"])
        state = self.model.init_state(x["C"][:, 0])
        for i in range(3):
            state, _ = self.model.step(state, x["tokens"][:, i], x["R"][:, i], x["C"][:, i], x["intr"][:, i])
        for key in ("M", "Z", "P", "mass", "G"):
            torch.testing.assert_close(state[key], full[key])

    def test_fixed_probe_compatibility(self):
        x = inputs(K=2)
        views = Views(x["tokens"][0], x["R"][0], x["C"][0], x["intr"][0], np.arange(2))
        rep = self.model(views)
        probe = OccupancyProbe(self.model.out_dim + self.model.query_dim).eval()
        result = probe_logits(probe, rep, views, torch.tensor([[0., 0., 1.], [0., 0., 2.]]))
        self.assertEqual(result.shape, (2,))
        self.assertTrue(torch.isfinite(result).all())

    def test_query_reads_paired_geometry_memory(self):
        x = inputs(K=2)
        state, _ = self.model.stream(x["tokens"], x["R"], x["C"], x["intr"])
        points = torch.tensor([[0., 0., 1.], [0., 0., 2.]])
        original = self.model.point_all(state, 0, points)["feat"]
        shifted = self.model.point_all({**state, "P": state["P"] + 0.5}, 0, points)["feat"]
        self.assertFalse(torch.allclose(original, shifted))

    def test_training_backward_and_ema(self):
        full = inputs(B=2, K=3)
        few = {key: value[:, :2] for key, value in full.items()}
        full["mask"][1, 2] = False
        batch = {"few": few, "all": full, "video_id": ["a", "b"],
                 "questions": {"X": torch.tensor([[[0., 0., 1.], [0., 0., 2.], [0., 0., 3.], [0., 0., 4.]]]).repeat(2, 1, 1),
                               "y": torch.tensor([[1., 1., 0., 0.]]).repeat(2, 1),
                               "hidden": torch.tensor([[False, True, False, True]]).repeat(2, 1)},
                 "plans": [{"student_k": 2, "teacher_k": 3, "near_hidden": 1,
                            "union_hidden": 1, "distant_extra": 0}] * 2}
        teacher = copy.deepcopy(self.model).requires_grad_(False).eval()
        predictor = nn.Linear(384, 384)
        loss, stats = train_batch(self.model, teacher, predictor, batch)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for module in (self.model.depth_q, self.model.depth_k, self.model.value, predictor):
            self.assertIsNotNone(module.weight.grad)
            self.assertTrue(torch.isfinite(module.weight.grad).all())
            self.assertGreater(module.weight.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        self.assertEqual(stats["hidden_surface_questions"], 1)

    def test_checkpoint_restores_geometry_configuration(self):
        with temp_folder() as folder:
            path = Path(folder) / "model.pt"
            model = get_model("dinov2_depth_attention", ckpt=None)
            torch.save({"model": model.state_dict(), "args": {"no_geometry_prior": True, "spatial_scale": 0.3}}, path)
            loaded = get_model("dinov2_depth_attention", ckpt=str(path))
            self.assertFalse(loaded.geometry_prior)
            self.assertEqual(loaded.spatial_scale, 0.3)
            self.assertTrue(loaded.trained)


class HiddenTargetTests(unittest.TestCase):
    def test_first_observation(self):
        first = first_observation(np.array([0, 2, 4, 5]), np.array([0, 1, 1, 2, 3]), 4, 3)
        np.testing.assert_array_equal(first, [1, 1, 2, 3])

    def test_earliest_prefix_includes_distant_closure(self):
        occ = np.array([[0., 0., 0.], [0.4, 0., 0.], [5., 0., 0.], [8., 0., 0.]])
        first = np.array([1, 3, 2, 4])
        plan = prefix_plan(occ, first, 1, 0.6)
        self.assertEqual(plan, {"teacher_k": 3, "near_hidden": 1, "union_hidden": 2, "distant_extra": 1})
        self.assertEqual(prefix_plan(occ, first, 1, 0)["teacher_k"], 1)
        self.assertEqual(prefix_plan(occ, first, 1, 9)["teacher_k"], 4)

    def test_training_split_guard_precedes_depth_loading(self):
        with temp_folder() as folder:
            p = Path(folder)
            (p / "meta.json").write_text(json.dumps({"split": "Validation"}))
            with self.assertRaisesRegex(ValueError, "Training"):
                HiddenTargetDataset([p], "unused")

    def test_partial_hidden_coverage_is_opt_in(self):
        occ = np.array([[0., 0., 0.], [0.1, 0., 0.], [0.2, 0., 0.], [0.3, 0., 0.]])
        first = np.array([1, 2, 3, 100])
        self.assertEqual(prefix_plan(occ, first, 1, 0.6)["teacher_k"], 100)
        self.assertEqual(prefix_plan(occ, first, 1, 0.6, target_coverage=0.6)["teacher_k"], 3)

    def test_dataset_union_labels_and_collation(self):
        with temp_folder() as folder:
            p = Path(folder)
            (p / "meta.json").write_text(json.dumps({"split": "Training", "space_group": "test"}))
            np.savez(p / "pack.npz", names=np.array(["a", "b", "c"]),
                     R_c2w=np.tile(np.eye(3), (3, 1, 1)), C=np.zeros((3, 3)),
                     intr=np.tile([200., 200., 127.5, 95.5], (3, 1)),
                     occ=np.array([[0., 0., 1.], [0.4, 0., 1.], [5., 0., 1.]], dtype=np.float32),
                     free=np.array([[0., 0., 0.5], [0.4, 0., 0.5]], dtype=np.float32),
                     occ_vis_ptr=np.array([0, 1, 2, 3]), occ_vis_idx=np.array([0, 2, 1]),
                     free_vis_ptr=np.array([0, 1, 2, 2]), free_vis_idx=np.array([0, 1]))
            np.save(p / "feats_test.npy", np.zeros((3, 384, 14, 18), np.float16))
            np.save(p / "depth_hist32_14x18.npy", np.full((3, 32, 14, 18), 1 / 32, np.float16))
            with closing(HiddenTargetDataset([p], "test", kmax=1, radius=0.6, points=16)) as ds:
                item = ds[0]
                self.assertEqual(item["plan"]["teacher_k"], 3)
                self.assertEqual(len(item["few"]["idx"]), 1)
                self.assertEqual(len(item["all"]["idx"]), 3)
                self.assertEqual(item["questions"]["y"].sum().item(), 8)
                self.assertTrue((item["questions"]["hidden"] & (item["questions"]["y"] > 0)).any())
                batch = collate_hidden_targets([item, ds[0]])
                self.assertEqual(tuple(batch["questions"]["X"].shape), (2, 16, 3))
                self.assertEqual(tuple(batch["all"]["mask"].shape), (2, 3))


if __name__ == "__main__":
    unittest.main()
