"""How many views does each question need? Oracle minimum K and stopping-rule baselines.

Everything here is post-hoc on `scripts/svs_eval.py` outputs: for one selector, the per-question
results at each K of a ladder (e.g. 1, 2, 4, 8, 16, plus all 32 views) form a [questions x rungs]
table. A "policy" picks one rung per question; its cost is the number of views shown and its
value is the VSI-style score (mean over question types).

Policies
- fixed K: every question gets the same rung (the usual curve).
- oracle: the smallest K whose score is within eps of the last rung (uses the answer; upper bound,
  and the label for a learned "how many" head).
- agreement: walk up the ladder, stop when the answer at K matches the answer at the previous K
  (numeric: relative difference <= tol). Label-free; costs one VLM call per rung visited.
- confidence: walk up, stop when the VLM's confidence passes a threshold (MC: max option
  probability; open-ended: exp(mean token log-prob)). Separate thresholds for MC and open-ended.
- coverage: stop at the first rung whose views see >= tau of the surface voxels that all 32 views
  see (ARKit depth). Question-agnostic amount, decided before calling the VLM.
- type_k: per question type, the smallest K whose mean score on fitting rooms is within a margin
  of that type's best K. The cheapest question-aware "how many" rule; any learned head must beat it.

Thresholds are chosen on one half of the scans and applied to the other half (2-fold
cross-fitting by scan), so no reported number uses its own labels to pick a threshold.
"""
import itertools
import json
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np


class Ladder:
    """Per-question results of one selector at increasing K."""

    def __init__(self, ks, rows):
        """ks: ascending view counts; rows: one list of svs_eval records per K, any order."""
        self.ks = np.asarray(ks, dtype=int)
        if len(self.ks) < 2 or np.any(np.diff(self.ks) <= 0):
            raise ValueError(f"need >= 2 ascending K values, got {ks}")
        by_k = [{r["qid"]: r for r in rs} for rs in rows]
        self.qids = sorted(by_k[0])
        if any(set(b) != set(self.qids) for b in by_k):
            raise ValueError("the K files do not contain the same questions")
        recs = [[b[q] for b in by_k] for q in self.qids]
        first = [r[0] for r in recs]
        self.types = np.array([r["type"] for r in first])
        self.scans = np.array([r.get("scan", r["qid"]) for r in first]).astype(str)
        self.open = np.array(["pred_text" in r for r in first])
        self.score = np.array([[x["score"] for x in r] for r in recs], dtype=float)
        self.pred = [[x["pred"] for x in r] for r in recs]
        self.views = [[tuple(x["views"]) for x in r] for r in recs]
        self.conf = np.array([[_confidence(x) for x in r] for r in recs], dtype=float)
        self.fold = np.array([zlib.crc32(s.encode()) % 2 for s in self.scans])
        self.coverage = None  # [Q, R] fraction of the 32-view surface, set by attach_coverage

    def __len__(self):
        return len(self.qids)

    def subset_types(self, types):
        keep = np.isin(self.types, list(types))
        if not keep.any():
            raise ValueError(f"no questions of types {types}")
        out = object.__new__(Ladder)
        for k, v in vars(self).items():
            if isinstance(v, np.ndarray) and v.shape[:1] == (len(self),) and k != "ks":
                v = v[keep]
            elif isinstance(v, list):
                v = [x for x, m in zip(v, keep) if m]
            setattr(out, k, v)
        return out


def _confidence(rec):
    if "logp" in rec:
        return float(np.exp(np.max(rec["logp"])))
    if "gen_logp" in rec and rec["gen_logp"] is not None:
        return float(np.exp(rec["gen_logp"]))
    return np.nan


def load_ladder(eval_dir, method, ks=None, reference="all_K32"):
    """Read `<method>_K<k>.jsonl` from an svs_eval output directory, or from its `<method>/`
    subdirectory (one svs_eval run per method, as slurm/svs_06_ladder.sbatch writes). The
    reference file (all 32 views; also looked up in `all/`) is appended as the last rung when
    the method has no K=32 file of its own."""
    root = Path(eval_dir)
    eval_dir = root / method if (root / method).is_dir() else root
    if ks is None:
        ks = sorted(int(p.stem.rsplit("_K", 1)[1]) for p in eval_dir.glob(f"{method}_K*.jsonl"))
    files = [eval_dir / f"{method}_K{k}.jsonl" for k in ks]
    ref = next((d / f"{reference}.jsonl" for d in (eval_dir, root / "all", root)
                if (d / f"{reference}.jsonl").exists()), root / f"{reference}.jsonl")
    if reference and 32 not in ks and ref.exists():
        ks, files = list(ks) + [32], files + [ref]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"missing eval files: {missing}")
    return Ladder(ks, [[json.loads(l) for l in f.read_text().splitlines() if l.strip()] for f in files])


def attach_coverage(ladder, measure_views):
    """measure_views(scan, views) -> distinct surface voxels or None (missing depth); e.g.
    conditioning.coverage.surface_measure_reader(root, manifest, 0.05, "distinct-voxels")."""
    cov = np.full(ladder.score.shape, np.nan)
    for i, (scan, views) in enumerate(zip(ladder.scans, ladder.views)):
        whole = measure_views(int(scan), tuple(range(32)))
        if not whole:
            continue
        for r, v in enumerate(views):
            d = measure_views(int(scan), tuple(sorted(set(v))))
            cov[i, r] = np.nan if d is None else d / whole
    ladder.coverage = cov
    return int(np.isnan(cov).any(1).sum())


# ----------------------------------------------------------------------------- policies
# Each policy: choose(ladder, param, fit) -> (rung index per question, VLM calls per question,
# views processed per question). `fit` marks the questions whose answers a rule may learn from.

def _first(stop):
    """First True per row; last column when none."""
    stop = stop.copy()
    stop[:, -1] = True
    return stop.argmax(1)


def _sequential_cost(ladder, idx):
    return idx + 1, np.cumsum(ladder.ks)[idx]


def _single_cost(ladder, idx):
    return np.ones_like(idx), ladder.ks[idx]


def fixed(ladder, r, fit=None):
    idx = np.full(len(ladder), r)
    return (idx, *_single_cost(ladder, idx))


def oracle(ladder, eps, fit=None):
    ref = ladder.score[:, -1:]
    idx = _first(ladder.score >= ref - eps - 1e-12)
    return (idx, *_single_cost(ladder, idx))


def _same(a, b, is_open, tol):
    if a is None or b is None:
        return False
    if not is_open:
        return a == b
    return abs(a - b) <= tol * max(abs(b), 1e-6)


def agreement(ladder, param, fit=None):
    tol, need = param
    agree = np.zeros(ladder.score.shape, bool)
    for i, (preds, o) in enumerate(zip(ladder.pred, ladder.open)):
        run = 0
        for r in range(1, len(preds)):
            run = run + 1 if _same(preds[r], preds[r - 1], o, tol) else 0
            agree[i, r] = run >= need
    idx = _first(agree)
    return (idx, *_sequential_cost(ladder, idx))


def confidence(ladder, param, fit=None):
    tau_mc, tau_open = param
    tau = np.where(ladder.open, tau_open, tau_mc)[:, None]
    idx = _first(np.nan_to_num(ladder.conf, nan=-1.0) >= tau)
    return (idx, *_sequential_cost(ladder, idx))


def coverage(ladder, tau, fit=None):
    if ladder.coverage is None:
        raise ValueError("coverage policy needs attach_coverage")
    idx = _first(np.nan_to_num(ladder.coverage, nan=-1.0) >= tau)
    return (idx, *_single_cost(ladder, idx))


def type_k(ladder, margin, fit):
    idx = np.full(len(ladder), len(ladder.ks) - 1)
    for t in np.unique(ladder.types):
        rows = (ladder.types == t) & fit
        if not rows.any():
            continue
        mean = ladder.score[rows].mean(0)
        idx[ladder.types == t] = int(np.argmax(mean >= mean.max() - margin - 1e-12))
    return (idx, *_single_cost(ladder, idx))


def default_grids(ladder):
    conf_mc = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.01]
    conf_open = [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 1.01]
    grids = {
        "agreement": list(itertools.product([0.0, 0.05, 0.1, 0.2, 0.3], [1, 2])),
        "type_k": [0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12],
    }
    if np.isfinite(ladder.conf).any():
        grids["confidence"] = list(itertools.product(conf_mc, conf_open))
    if ladder.coverage is not None:
        grids["coverage"] = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    return grids


POLICIES = {"agreement": agreement, "confidence": confidence, "coverage": coverage, "type_k": type_k}
FITTED = {"type_k"}  # policies that learn from answers; evaluated cross-fitted


# ----------------------------------------------------------------------------- evaluation

def type_mean(values, types, mask=None):
    mask = np.ones(len(values), bool) if mask is None else mask
    means = [values[mask & (types == t)].mean() for t in np.unique(types[mask])]
    return float(np.mean(means))


def summarize(ladder, idx, calls, processed, mask=None):
    mask = np.ones(len(ladder), bool) if mask is None else mask
    s = ladder.score[np.arange(len(ladder)), idx]
    views = ladder.ks[idx]
    return {
        "score": type_mean(s, ladder.types, mask),
        "mean_views": float(views[mask].mean()),
        "mean_vlm_calls": float(calls[mask].mean()),
        "mean_views_processed": float(processed[mask].mean()),
        "per_type": {t: {"score": float(s[mask & (ladder.types == t)].mean()),
                         "mean_views": float(views[mask & (ladder.types == t)].mean())}
                     for t in np.unique(ladder.types[mask])},
    }


def _crossfit(ladder, policy, param):
    """Apply a fitted policy to each fold using the other fold's answers."""
    out = [np.zeros(len(ladder), int) for _ in range(3)]
    for f in (0, 1):
        res = policy(ladder, param, ladder.fold != f)
        for o, r in zip(out, res):
            o[ladder.fold == f] = r[ladder.fold == f]
    return out


def _run(ladder, name, param, fit=None):
    policy = POLICIES[name]
    if name in FITTED and fit is None:
        return _crossfit(ladder, policy, param)
    return policy(ladder, param, np.ones(len(ladder), bool) if fit is None else fit)


def pareto(points):
    """Keep points no other point beats on both fewer views and higher score."""
    pts = sorted(points, key=lambda p: (p["mean_views"], -p["score"]))
    front, best = [], -np.inf
    for p in pts:
        if p["score"] > best + 1e-12:
            front.append(p)
            best = p["score"]
    return front


def curves(ladder, grids):
    out = {}
    for name, grid in grids.items():
        pts = []
        for param in grid:
            res = summarize(ladder, *_run(ladder, name, param))
            pts.append({"param": _jsonable(param), **res})
        out[name] = {"all": pts, "pareto": pareto(pts)}
    return out


def fixed_interpolated(ladder, views):
    """Per-question expected score of randomly mixing the two fixed rungs around `views`
    so that the mean number of views equals `views` exactly."""
    ks = ladder.ks
    views = float(np.clip(views, ks[0], ks[-1]))
    hi = int(np.searchsorted(ks, views, side="left"))
    if ks[hi] == views:
        return ladder.score[:, hi]
    lo = hi - 1
    w = (ks[hi] - views) / (ks[hi] - ks[lo])
    return w * ladder.score[:, lo] + (1 - w) * ladder.score[:, hi]


def matched_budget(ladder, grids, budgets, draws=2000, seed=0):
    """For each budget B and policy: on each fold, pick the parameter with the best score among
    those with mean views <= B on the other fold, apply it here. Compare to the fixed-K curve
    interpolated at the same realized mean views, with a scan bootstrap interval."""
    rng = np.random.default_rng(seed)
    scans, inv = np.unique(ladder.scans, return_inverse=True)
    boot = [np.bincount(rng.integers(len(scans), size=len(scans)), minlength=len(scans))
            for _ in range(draws)]
    out = {}
    for budget in budgets:
        out[str(budget)] = res_b = {}
        for name, grid in grids.items():
            idx = np.zeros(len(ladder), int)
            calls, processed = np.zeros_like(idx), np.zeros_like(idx)
            chosen = []
            for f in (0, 1):
                fit = ladder.fold != f
                cands = []
                for param in grid:
                    r = _run(ladder, name, param, fit)
                    s = summarize(ladder, *r, mask=fit)
                    cands.append((s["mean_views"] <= budget + 1e-9, s["score"] if s["mean_views"] <= budget + 1e-9
                                  else -s["mean_views"], param, r))
                ok, _, param, r = max(cands, key=lambda c: (c[0], c[1]))
                chosen.append({"fold": f, "param": _jsonable(param), "fit_within_budget": bool(ok)})
                here = ladder.fold == f
                idx[here], calls[here], processed[here] = r[0][here], r[1][here], r[2][here]
            res = summarize(ladder, idx, calls, processed)
            s = ladder.score[np.arange(len(ladder)), idx]
            base = fixed_interpolated(ladder, res["mean_views"])
            diff = s - base
            samples = []
            for w in boot:
                wq = w[inv].astype(float)
                if all((wq[ladder.types == t] > 0).any() for t in np.unique(ladder.types)):
                    samples.append(np.mean([np.average(diff[ladder.types == t], weights=wq[ladder.types == t])
                                            for t in np.unique(ladder.types)]))
            res_b[name] = {**res, "chosen": chosen,
                           "fixed_k_same_views": type_mean(base, ladder.types),
                           "gain_vs_fixed": type_mean(diff, ladder.types),
                           "gain_ci95": [float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))]
                           if samples else None}
    return out


def kstar(ladder, eps):
    idx = oracle(ladder, eps)[0]
    return ladder.ks[idx]


def kstar_distribution(ladder, eps_list):
    out = {}
    for eps in eps_list:
        k = kstar(ladder, eps)
        out[str(eps)] = {
            t: {"n": int((ladder.types == t).sum()),
                "median_k": float(np.median(k[ladder.types == t])),
                "mean_k": float(k[ladder.types == t].mean()),
                "fraction_at_k": {str(int(x)): float(np.mean(k[ladder.types == t] == x)) for x in ladder.ks}}
            for t in np.unique(ladder.types)}
    return out


def kstar_records(ladder, eps_list, method):
    for i, q in enumerate(ladder.qids):
        yield {"qid": q, "scan": ladder.scans[i], "type": str(ladder.types[i]), "method": method,
               "ks": ladder.ks.tolist(), "scores": ladder.score[i].tolist(),
               "k_star": {str(e): int(ladder.ks[oracle(ladder, e)[0][i]]) for e in eps_list}}


def analyze(ladder, method, eps_list=(0.0, 0.1), budgets=(2, 4, 6), draws=2000):
    grids = default_grids(ladder)
    fixed_curve = [{"k": int(k), **summarize(ladder, *fixed(ladder, r))} for r, k in enumerate(ladder.ks)]
    oracle_curve = [{"eps": e, **summarize(ladder, *oracle(ladder, e))} for e in eps_list]
    return {
        "method": method,
        "ks": ladder.ks.tolist(),
        "questions": len(ladder),
        "scans": int(len(np.unique(ladder.scans))),
        "types": sorted(np.unique(ladder.types).tolist()),
        "confidence_available": bool(np.isfinite(ladder.conf).any()),
        "coverage_missing_questions": None if ladder.coverage is None
        else int(np.isnan(ladder.coverage).any(1).sum()),
        "fixed": fixed_curve,
        "oracle": oracle_curve,
        "kstar_by_type": kstar_distribution(ladder, eps_list),
        "curves": curves(ladder, grids),
        "matched_budget": matched_budget(ladder, grids, budgets, draws=draws),
    }


def _jsonable(p):
    return list(p) if isinstance(p, tuple) else p
