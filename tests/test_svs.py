"""Experiment 2 (svs): geometry, metrics, datamodel, set model, and CPU end-to-end plumbing."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from svs import select as S  # noqa: E402
from svs.metrics import mra, parse_letter, parse_number  # noqa: E402
from svs.model import SetValueNet, fit_datamodel, greedy_select  # noqa: E402
from svs.qa import Obj, direction, make_questions  # noqa: E402


def box(label, c, size):
    c, h = np.array(c, float), np.array(size, float) / 2
    signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])
    return Obj(label, c + signs * h)


def test_box_geometry_and_direction():
    o = box("table", [1, 2, 0.4], [1.2, 0.8, 0.75])
    assert np.allclose(o.centroid, [1, 2, 0.4]) and np.allclose(sorted(o.extents), [0.75, 0.8, 1.2])
    stand, face = box("bed", [0, 0, 0.5], [0.1] * 3), box("sofa", [0, 2, 0.5], [0.1] * 3)  # facing +y
    ang_left, _, _ = direction(stand, face, box("tv_monitor", [-1, 1, 0.5], [0.1] * 3))
    ang_right_back, _, _ = direction(stand, face, box("sink", [1, -1, 0.5], [0.1] * 3))
    assert 30 < ang_left < 60 and -150 < ang_right_back < -120


def test_make_questions_valid():
    objs = [box("chair", [0, 0, .4], [.5, .5, .9]), box("chair", [1, 0, .4], [.5, .5, .9]),
            box("table", [.5, 1.5, .4], [1.2, .8, .75]), box("sofa", [3, 3, .4], [2, .9, .8]),
            box("bed", [-3, 2, .3], [2, 1.6, .6]), box("tv_monitor", [2, -2, 1], [1, .1, .6]),
            box("sink", [-2, -3, .9], [.5, .4, .2])]
    qs = make_questions(objs, np.random.default_rng(0), per_type=3)
    types = {q["type"] for q in qs}
    assert {"object_counting", "object_size_estimation", "object_abs_distance", "object_rel_distance"} <= types
    for q in qs:
        assert 0 <= q["answer_idx"] < len(q["options"]) and len(set(q["options"])) == len(q["options"])
        if q["type"] == "object_counting" and "chair" in q["question"]:
            assert q["answer_value"] == 2 and q["options"][q["answer_idx"]] == "2"
        if q["type"] == "object_size_estimation" and "sofa" in q["question"]:
            assert q["answer_value"] == 200
        if q["type"].startswith("object_rel_direction"):
            s, f, z = (objs[i] for i in q["objects"])
            ang, _, _ = direction(s, f, z)
            want = {"easy": "left" if ang > 0 else "right",
                    "medium": "back" if abs(ang) >= 135 else ("left" if ang > 0 else "right"),
                    "hard": ("front-" if abs(ang) < 90 else "back-") + ("left" if ang > 0 else "right")}
            assert q["options"][q["answer_idx"]] == want[q["type"].rsplit("_", 1)[1]], (q, ang)
    assert any(q["type"] == "object_rel_direction_medium" for q in qs)
    assert any(q["question"].startswith("How many chair(s)") for q in qs)


def test_metrics():
    assert mra(10, 10) == 1.0 and mra(None, 3) == 0.0 and mra(30, 10) == 0.0
    assert 0 < mra(11.5, 10) < 1
    assert parse_number("about 2.5 meters") == 2.5 and parse_number("three") == 3.0 and parse_number("n/a") is None
    assert parse_letter("B. chair", 4) == 1 and parse_letter("The answer is C", 4) == 2 and parse_letter("E", 4) is None


def test_datamodel_recovers_weights():
    rng = np.random.default_rng(0)
    w_true = np.zeros(32)
    w_true[[3, 7]] = [1.5, 0.8]
    subs = [sorted(rng.permutation(32)[:rng.integers(1, 12)]) for _ in range(200)]
    y = [-2 + w_true[s].sum() + rng.normal(0, .05) for s in subs]
    _, w = fit_datamodel(subs, y, lam=0.1)
    assert set(np.argsort(-w)[:2]) == {3, 7}


def test_selectors():
    ts = np.arange(32)[::-1].astype(float)
    assert S.uniform_time(ts, 4) == [27, 19, 11, 3]
    vis = np.zeros((32, 3), bool)
    vis[5, 0] = vis[9, 1] = vis[9, 2] = True
    assert set(S.coverage_gt(vis, [0, 1], 2)) == {5, 9}
    img = np.eye(32)
    rel = np.arange(32.0)
    assert S.mmr(rel, img, 3)[0] == 31 and len(set(S.mmr(rel, img, 5))) == 5


def test_set_model_learns_complementarity():
    """Each question needs two items, A and B. Item A appears in 3 near-duplicate views, which
    are the most question-relevant; B appears in one less similar view. Value = 0.5*[A seen] +
    0.5*[B seen]. Top-2 by relevance picks two A duplicates; greedy on the set model must
    pick one A view and the B view."""
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    V, D, Nq = 32, 16, 128
    feats, txt, A, B = torch.randn(Nq, V, D), torch.zeros(Nq, D), [], []
    for i in range(Nq):
        ea, eb = torch.randn(D), torch.randn(D)
        perm = rng.permutation(V)
        A.append(perm[:3])
        B.append(int(perm[3]))
        feats[i, A[-1]] = 2 * ea + 0.1 * torch.randn(3, D)
        feats[i, B[-1]] = eb + 0.5 * torch.randn(D)
        txt[i] = ea + 0.6 * eb
    net = SetValueNet(D, D, d=64, layers=2, heads=4, n_grid=0, dropout=0.0)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    pose = torch.zeros(Nq, V, 9)

    def value(i, m):
        return 0.5 * float(m[A[i]].any()) + 0.5 * float(m[B[i]])

    for _ in range(1500):
        qi = torch.randint(0, Nq, (64,))
        mem = torch.rand(64, V) < torch.rand(64, 1) * 0.25
        y = torch.tensor([value(int(qi[b]), mem[b]) for b in range(64)])
        loss = torch.nn.functional.mse_loss(net(net.encode_views(feats[qi], None, pose[qi]), txt[qi], mem), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    hits = relevance_hits = 0
    for i in range(Nq):
        order, _, _ = greedy_select(net, net.encode_views(feats[i:i + 1], None, pose[i:i + 1]), txt[i:i + 1], 2)
        m = torch.zeros(V, dtype=torch.bool)
        m[order] = True
        hits += value(i, m) == 1.0
        m = torch.zeros(V, dtype=torch.bool)
        m[S.topk((feats[i] @ txt[i]).numpy(), 2)] = True
        relevance_hits += value(i, m) == 1.0
    assert relevance_hits / Nq < 0.2, relevance_hits / Nq
    assert hits / Nq > 0.6, (hits / Nq, relevance_hits / Nq)


# ---------------------------------------------------------------- CPU end-to-end plumbing
@pytest.fixture(scope="module")
def fake_pipeline(tmp_path_factory):
    """Two fake scans (Training + Validation) -> manifest, packed images, questions, fake SigLIP."""
    from test_prep_fake import make_fake_scan
    import prep_arkitscenes as prep
    from extract_features import _pack_one
    tmp = tmp_path_factory.mktemp("svs")
    root = tmp / "3dod"
    make_fake_scan(root, vid="41069021")
    v2 = make_fake_scan(root, vid="41069022")
    (root / "Validation").mkdir()
    (root / "Training" / v2).rename(root / "Validation" / v2)
    for vid in ("41069021", v2):        # add more objects so every question type can appear
        fold = "Training" if vid == "41069021" else "Validation"
        ann_p = root / fold / vid / f"{vid}_3dod_annotation.json"
        ann = json.loads(ann_p.read_text())
        for lab, c in [("sofa", [50, 50, 40]), ("bed", [350, 350, 30]), ("sink", [350, 50, 90]),
                       ("chair", [220, 120, 50]), ("tv_monitor", [60, 380, 100])]:
            ann["data"].append({"label": lab, "segments": {"obb": {"centroid": c, "axesLengths": [60, 60, 60],
                                                                   "normalizedAxes": [1, 0, 0, 0, 1, 0, 0, 0, 1]}}})
        ann_p.write_text(json.dumps(ann))
    pargs = argparse.Namespace(root=root, camera_convention="opencv", up_axis="+z", n_views=32, fps_alpha=1.0,
                               ts_tol=0.05, box_scale=0.01)
    recs = [prep.process_scan(s, pargs, {}) for s in prep.find_scans(root)]
    assert all("error" not in r for r in recs), recs
    data = tmp / "data"
    (data / "svs").mkdir(parents=True)
    (data / "arkit_manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    pack = tmp / "packed"
    pack.mkdir()
    for i, r in enumerate(recs):
        _pack_one((i, r, argparse.Namespace(image_root=root, long_side=224, pack_dir=pack)))
    run = lambda *a: subprocess.run([sys.executable, *map(str, a)], cwd=ROOT, check=True,  # noqa: E731
                                    capture_output=True, text=True).stdout
    out = run("scripts/svs_make_questions.py", "--manifest", data / "arkit_manifest.jsonl", "--root", root,
              "--out", data / "svs", "--workers", 1, "--val-frac", 0.0, "--per-type", 4)
    qs = [json.loads(l) for l in (data / "svs" / "questions.jsonl").read_text().splitlines()]
    assert {q["split"] for q in qs} == {"train", "test"}, out
    # fake SigLIP store
    sg = data / "svs" / "siglip"
    sg.mkdir()
    rng = np.random.default_rng(0)
    img = rng.normal(size=(2, 32, 24)).astype(np.float16)
    np.save(sg / "img.npy", img / np.linalg.norm(img, axis=-1, keepdims=True))
    np.save(sg / "grid.npy", rng.normal(size=(2, 32, 4, 24)).astype(np.float16))
    np.save(sg / "txt.npy", rng.normal(size=(len(qs), 24)).astype(np.float16))
    (sg / "txt_qids.json").write_text(json.dumps([q["qid"] for q in qs]))
    return dict(tmp=tmp, data=data, pack=pack, qs=qs, run=run)


def test_scenes_visibility(fake_pipeline):
    scenes = [json.loads(l) for l in (fake_pipeline["data"] / "svs" / "scenes.jsonl").read_text().splitlines()]
    assert len(scenes) == 2
    vis = np.array(scenes[0]["vis"])
    assert vis.shape == (32, len(scenes[0]["labels"])) and vis.any()


def test_teacher_train_eval_plumbing(fake_pipeline):
    from svs_teacher_label import label_questions
    from svs.vlm import FakeVLM
    p, data = fake_pipeline, fake_pipeline["data"]
    tdir = data / "svs" / "teacher"
    tdir.mkdir()
    vlm = FakeVLM()
    label_questions(vlm, p["qs"], 32, 8, 4, tdir / "shard00of01.jsonl")
    n = vlm.calls
    label_questions(vlm, p["qs"], 32, 8, 4, tdir / "shard00of01.jsonl")      # resume: nothing new
    assert vlm.calls == n == 9 * len(p["qs"])
    # the train script needs a val split; reuse the test questions as "val" for plumbing only
    qfile = data / "svs" / "questions_tv.jsonl"
    qfile.write_text("".join(json.dumps({**q, "split": "val" if q["split"] == "test" else q["split"]}) + "\n"
                             for q in p["qs"]))
    for mode in ("set", "point"):
        out = p["run"]("scripts/svs_train_selector.py", "--mode", mode, "--teacher", tdir, "--siglip",
                       data / "svs" / "siglip", "--questions", qfile, "--manifest", data / "arkit_manifest.jsonl",
                       "--out", p["tmp"] / f"run_{mode}", "--steps", 20, "--eval-every", 10, "--d", 32,
                       "--layers", 1, "--bs", 4)
        assert "best val spearman" in out, out
    out = p["run"]("scripts/svs_eval.py", "--questions", data / "svs" / "questions.jsonl", "--splits", "test",
                   "--manifest", data / "arkit_manifest.jsonl", "--pack-dir", p["pack"], "--scenes",
                   data / "svs" / "scenes.jsonl", "--siglip", data / "svs" / "siglip", "--teacher", tdir,
                   "--student-set", p["tmp"] / "run_set" / "best.pt", "--student-point",
                   p["tmp"] / "run_point" / "best.pt", "--methods", "all", "uniform_time", "fps", "random",
                   "siglip_topk", "siglip_mmr", "coverage_gt", "teacher_dm", "student_point", "student_set",
                   "student_set_adapt", "--ks", 2, 4, "--deltas", 0.5, "--out", p["tmp"] / "eval", "--fake-vlm")
    summary = json.loads((p["tmp"] / "eval" / "summary.json").read_text())
    assert {"all_K32", "teacher_dm_K4", "student_set_K2", "student_set_adapt_d0.5"} <= set(summary), out
    # MC questions only (the fake VLM can't answer numeric ones): the fake teacher's datamodel and
    # all 32 views contain the useful views, so they must beat random at K=2
    def mc(name):
        rows = [json.loads(l) for l in (p["tmp"] / "eval" / f"{name}.jsonl").read_text().splitlines()]
        return np.mean([r["score"] for r in rows if r["type"] in
                        ("object_rel_distance", "object_rel_direction_easy", "object_rel_direction_hard")])
    assert mc("all_K32") > 0.9 and mc("teacher_dm_K2") > mc("random_K2") + 0.2, \
        (mc("all_K32"), mc("teacher_dm_K2"), mc("random_K2"))
