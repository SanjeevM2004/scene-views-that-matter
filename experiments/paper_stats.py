"""Every number in the paper, computed from the result files (no hand-typed numbers).

Protocol A  greedy first-k pool frames, all hidden voxels of the 20 test rooms     results/fair_eval/frames_curve.json
            (+ ablation rows on the same protocol)                                    results/fair_eval/ablation_curve.json
Protocol B  k random pool frames (5 seeds), scored on what held-out test frames see and the given frames did not,
            threshold-free AUC; 20 test rooms + 15 new rooms                         results/fair_eval/{test,new}.jsonl
Cost        mixer time vs. k                                                          results/fair_eval/bench_mixers.json
Full-room   evaluate.py metrics (all labelled voxels, k = 0..100)                     results/performance/<run>/metrics.csv

Statistics: mean +- sample std over rooms (a room's value = mean over its seeds in protocol B); paired tests over
rooms: per-room difference averaged over k, bootstrap 95% CI (10k resamples), one-sided sign test.

  python experiments/paper_stats.py   ->  results/paper/stats.json  and  report/tables/*.tex
"""
from __future__ import annotations

import json
import sys
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FE = ROOT / "results" / "fair_eval"
PERF = ROOT / "results" / "performance"
OUT = ROOT / "results" / "paper"
TAB = ROOT / "report" / "tables"
KS = ("1", "2", "3", "5", "10", "20")


def ms(v):
    v = np.asarray([x for x in v if x == x], float)
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def paired(d, seed=0):
    d = np.asarray(d, float)
    g = np.random.default_rng(seed)
    bs = d[g.integers(0, len(d), (10000, len(d)))].mean(1)
    w = int((d > 0).sum())
    return dict(mean=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                wins=w, n=len(d), p=sum(comb(len(d), i) for i in range(w, len(d) + 1)) / 2 ** len(d))


def fmt(m, s, d=3, bold=False):
    t = f"{m:.{d}f}\\,{{\\scriptsize$\\pm${s:.{d}f}}}"
    return f"\\textbf{{{m:.{d}f}}}\\,{{\\scriptsize$\\pm${s:.{d}f}}}" if bold else t


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    S = {}
    # ---------------- protocol A
    A = json.loads((FE / "frames_curve.json").read_text())
    rooms = sorted(A)
    keysA = ["vggt_own", "vggt_true", "cut3r_own", "cut3r_true", "point3r_own", "point3r_true", "mix_vggt", "mix_cut3r",
             "mix_point3r", "ours", "control"]
    S["A"] = {m: {k: {met: ms([A[v][k][m][met] for v in rooms]) for met in ("f1", "fill", "prec")} for k in KS
                  if m in A[rooms[0]][k]} for m in keysA}
    S["A_seen"] = {k: ms([A[v][k]["seen_frac"] for v in rooms]) for k in KS}
    S["A_n"] = len(rooms)
    # paired tests, ours vs. each mixer (mean over k per room)
    S["claim2"] = {}
    for m in ("mix_vggt", "mix_cut3r", "mix_point3r"):
        S["claim2"][m] = {met: paired([np.mean([A[v][k]["ours"][met] - A[v][k][m][met] for k in KS]) for v in rooms])
                          for met in ("f1", "fill", "prec")}
    # per-room mean over k (for the mixer table)
    S["A_kmean"] = {m: {met: ms([np.mean([A[v][k][m][met] for k in KS]) for v in rooms]) for met in ("f1", "fill", "prec")}
                    for m in keysA if m != "vggt_own"}
    # claim 1: pipeline gain per architecture at k = 10 (paired)
    S["claim1"] = {}
    for b in ("vggt", "cut3r", "point3r"):
        S["claim1"][b] = {met: paired([A[v]["10"][f"mix_{b}"][met] - A[v]["10"][f"{b}_true"][met] for v in rooms])
                          for met in ("f1", "fill")}
    # ---------------- protocol B
    S["B"] = {}
    for grp in ("test", "new"):
        rows = [json.loads(l) for l in (FE / f"{grp}.jsonl").read_text().splitlines()]
        meths = sorted(set(m for r in rows for m in r["voxel"]))
        S["B"][grp] = {}
        for k in (5, 10, 20):
            per = {}
            for m in meths:
                d = {}
                for r in rows:
                    if r["k"] == k and m in r["voxel"]:
                        v = r["voxel"][m]["auc"]
                        if v == v:
                            d.setdefault(r["vid"], []).append(v)
                per[m] = ms([np.mean(x) for x in d.values()]) + (len(d),)
            S["B"][grp][k] = per
        # paired ours vs mixers / pipeline vs conventional (AUC, mean over k per room)
        def room_auc(m):
            d = {}
            for r in rows:
                if m in r["voxel"] and r["voxel"][m]["auc"] == r["voxel"][m]["auc"]:
                    d.setdefault(r["vid"], {}).setdefault(r["k"], []).append(r["voxel"][m]["auc"])
            return {v: np.mean([np.mean(x) for x in kk.values()]) for v, kk in d.items()}
        S["B"][grp]["paired"] = {}
        ro = room_auc("ours")
        for m in ("mix_vggt", "mix_cut3r", "mix_point3r", "control"):
            rm_ = room_auc(m)
            common = sorted(set(ro) & set(rm_))
            S["B"][grp]["paired"][f"ours-{m}"] = paired([ro[v] - rm_[v] for v in common])
        for b in ("vggt", "cut3r", "point3r"):
            rp, rc = room_auc(f"mix_{b}"), room_auc(f"{b}_ft")
            common = sorted(set(rp) & set(rc))
            S["B"][grp]["paired"][f"{b}:pipe-conv"] = paired([rp[v] - rc[v] for v in common])
    # ---------------- cost
    B = json.loads((FE / "bench_mixers.json").read_text())
    S["cost"] = {m: B[m] for m in ("ours", "mix_vggt", "mix_cut3r", "mix_point3r")}
    # ---------------- ablation (protocol A, same rooms) if available
    ab = FE / "ablation_curve.json"
    if ab.exists():
        AB = json.loads(ab.read_text())
        S["abl"] = {m: {k: {met: ms([AB[m][v][k][met] for v in AB[m]]) for met in ("f1", "fill", "prec", "auc")}
                        for k in KS} | {"n": len(AB[m])} for m in AB}
        S["abl_kmean"] = {m: {met: ms([np.mean([AB[m][v][k][met] for k in KS]) for v in AB[m]])
                              for met in ("f1", "fill", "prec", "auc")} for m in AB}
        o = AB["dinov2_depth_fuse"]
        S["claim2_aucA"] = {m: paired([np.mean([o[v][k]["auc"] - AB[m][v][k]["auc"] for k in KS]) for v in o])
                            for m in ("dinov2_mix_vggt", "dinov2_mix_cut3r", "dinov2_mix_point3r") if m in AB}
        S["abl_vs_ours"] = {m: {met: paired([np.mean([o[v][k][met] - AB[m][v][k][met] for k in KS]) for v in o])
                                for met in ("f1", "auc")} for m in AB if m != "dinov2_depth_fuse"}
    # ---------------- full-room metrics (evaluate.py), k95 and tau of the proposal
    S["full"] = {}
    from scipy.optimize import curve_fit
    for run in ("dinov2", "dinov2_depth_distill", "dinov2_vggtmini", "dinov2_geostream", "dinov2_depth_ae",
                "dinov2_depth_fuse", "dinov2_mix_vggt", "dinov2_mix_cut3r", "dinov2_mix_point3r", "sota_vggt_w518"):
        f = PERF / run / "metrics.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        e = {}
        for k in (1, 5, 10, 20):
            sub = d[d.k == k]
            if len(sub):
                for c in ("R_ap", "R_iou", "R_unseen", "R_obj_auc", "R_lad_L3", "R_lad_L5", "B_ap", "O_iou", "O_ap"):
                    if c in sub:
                        e[f"{c}@{k}"] = ms(sub[c].values)
        mean = d.groupby("k")["R_ap"].mean() if "R_ap" in d else None
        if mean is not None and mean.index.max() >= 100:
            ks_, v = mean.index.values.astype(float), mean.values
            top = v[ks_ == 100][0]
            e["k95_ap"] = int(ks_[np.argmax(v >= 0.95 * top)])
            try:
                (a, tau), _ = curve_fit(lambda k, a, t: a * (1 - np.exp(-k / t)), ks_, v, p0=(v.max(), 5.0),
                                        maxfev=20000)
                e["tau_ap"], e["Ainf_ap"] = float(tau), float(a)
            except Exception:
                pass
        S["full"][run] = e
    # geometric O(k)
    d = pd.read_csv(PERF / "dinov2_depth_fuse" / "metrics.csv")
    mo = d.groupby("k")["O_iou"].mean()
    S["geo_k95_iou"] = int(mo.index.values[np.argmax(mo.values >= 0.95 * mo[100])])
    (OUT / "stats.json").write_text(json.dumps(S, indent=1, default=float))
    print("wrote", OUT / "stats.json")
    return S


if __name__ == "__main__":
    main()
