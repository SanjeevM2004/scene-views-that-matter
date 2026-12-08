"""Minimum-views analysis on synthetic svs_eval records (CPU, no data)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from svs import min_views as mv  # noqa: E402

KS = [1, 2, 4, 8, 32]
ROOT = Path(__file__).resolve().parents[1]


def synthetic(n=200, seed=0, need=None):
    """'count' questions need 8 views, 'size' questions need 1. MC answers are right once
    enough views are seen, and the confidence rises at the same point."""
    rng = np.random.default_rng(seed)
    rows = [[] for _ in KS]
    for i in range(n):
        t = "count" if i % 2 else "size"
        k_need = need or (8 if t == "count" else 1)
        for r, k in enumerate(KS):
            ok = k >= k_need
            pred = 0 if ok else int(rng.integers(1, 4))
            lp = np.log(np.array([0.9, 0.04, 0.03, 0.03]) if ok else np.full(4, 0.25))
            rows[r].append({"qid": f"q{i}", "scan": i // 4, "type": t, "views": list(range(k)),
                            "n_views": k, "pred": pred, "score": float(ok), "logp": lp.tolist()})
    return rows


def test_oracle_kstar_and_policies():
    L = mv.Ladder(KS, synthetic())
    k = mv.kstar(L, 0.0)
    assert set(k[L.types == "count"]) == {8} and set(k[L.types == "size"]) == {1}
    res = mv.summarize(L, *mv.oracle(L, 0.0))
    assert res["score"] == 1.0 and res["mean_views"] == 4.5

    # Confidence 0.9 appears exactly when the answer becomes right.
    idx, calls, processed = mv.confidence(L, (0.8, 0.8))
    assert np.array_equal(L.ks[idx], k)
    assert np.array_equal(calls, idx + 1) and np.array_equal(processed, np.cumsum(KS)[idx])

    # type_k learns 1 view for size and 8 for count from the other fold.
    s = mv.summarize(L, *mv._run(L, "type_k", 0.0))
    assert s["score"] == 1.0 and s["mean_views"] == 4.5

    # Fixed K=4 cannot answer counting; the interpolated fixed curve at 4.5 views stays below 1.
    assert mv.summarize(L, *mv.fixed(L, 2))["score"] == 0.5
    assert mv.type_mean(mv.fixed_interpolated(L, 4.5), L.types) < 0.6


def test_agreement_stops_on_stable_answers():
    rows = synthetic(n=8)
    L = mv.Ladder(KS, rows)
    idx = mv.agreement(L, (0.0, 1))[0]
    # The stable correct answer agrees with itself one rung after it appears (or at the end).
    for i, t in enumerate(L.types):
        assert L.ks[idx[i]] >= (2 if t == "size" else 8) or L.score[i, idx[i]] == 0


def test_numeric_agreement_tolerance():
    assert mv._same(10.0, 10.5, True, 0.1) and not mv._same(10.0, 12.0, True, 0.1)
    assert not mv._same(None, 3.0, True, 1.0) and mv._same(2, 2, False, 0)


def test_matched_budget_and_coverage():
    L = mv.Ladder(KS, synthetic())
    # Coverage grows with K the same way for every question: a question-agnostic rule.
    mv.attach_coverage(L, lambda scan, views: len(views))
    grids = mv.default_grids(L)
    assert {"agreement", "confidence", "coverage", "type_k"} <= set(grids)
    out = mv.matched_budget(L, grids, [6], draws=50)["6"]
    assert out["type_k"]["mean_views"] <= 6 and out["type_k"]["gain_vs_fixed"] > 0.2
    lo, hi = out["type_k"]["gain_ci95"]
    assert lo > 0
    # A question-agnostic stop rule is just another fixed K: no gain.
    assert abs(out["coverage"]["gain_vs_fixed"]) < 1e-9


def test_cli_end_to_end(tmp_path):
    rows = synthetic(n=40)
    for k, rs in zip(KS, rows):
        name = "all_K32" if k == 32 else f"siglip_mmr_K{k}"
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
    out = tmp_path / "mv"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "svs_min_views.py"), str(tmp_path),
                    "--methods", "siglip_mmr", "--draws", "20", "--out", str(out)], check=True, cwd=ROOT)
    res = json.loads((out / "siglip_mmr.json").read_text())
    assert res["ks"] == KS and res["questions"] == 40 and res["confidence_available"]
    labels = [json.loads(l) for l in (out / "siglip_mmr_kstar.jsonl").read_text().splitlines()]
    assert len(labels) == 40 and {r["k_star"]["0.0"] for r in labels} == {1, 8}


def test_per_method_layout(tmp_path):
    """slurm/svs_06_ladder.sbatch writes <out>/<method>/ and <out>/all/."""
    rows = synthetic(n=12)
    for k, rs in zip(KS, rows):
        d = tmp_path / ("all" if k == 32 else "fps")
        d.mkdir(exist_ok=True)
        (d / ("all_K32.jsonl" if k == 32 else f"fps_K{k}.jsonl")).write_text(
            "".join(json.dumps(r) + "\n" for r in rs))
    L = mv.load_ladder(tmp_path, "fps")
    assert L.ks.tolist() == KS and len(L) == 12
