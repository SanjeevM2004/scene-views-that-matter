"""Fit coverage-dependent aggregation weights on selection rooms and replay on held-out rooms."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from conditioning.coverage import surface_measure_reader
from conditioning.data import ALPHAS, KS, SELECTORS, TASKS, digest, write_json
from conditioning.report import Cube
from svs.data import read_jsonl

SPLITS = ("selection", "confirm", "test")
BANDS = ("lower", "middle", "upper")


def load_runs(primary, manifest_sha, metric):
    dirs = sorted(primary.glob("seed*/predictions"))
    if not dirs:
        raise ValueError(f"No primary seed predictions in {primary}")
    runs = []
    seeds = set()
    for folder in dirs:
        cubes = {}
        for split in SPLITS:
            path = folder / f"{split}-true.jsonl"
            meta = json.loads(path.with_suffix(".json").read_text())
            if meta["provenance"]["manifest_sha"] != manifest_sha:
                raise ValueError(f"Manifest differs from the prediction run: {path}")
            cube = Cube(path, metric, split)
            if meta["checkpoint"] != cube.checkpoint or meta["config"]["seed"] != cube.seed:
                raise ValueError(f"Prediction file and metadata disagree: {path}")
            if runs:
                ref = runs[0][split]
                if cube.targets != ref.targets or cube.frames != ref.frames:
                    raise ValueError(f"Unpaired questions or views across seeds: {path}")
            cubes[split] = cube
        for a, b in combinations(cubes.values(), 2):
            if a.checkpoint != b.checkpoint or a.seed != b.seed:
                raise ValueError(f"Different checkpoints across splits: {folder}")
            if set(a.rooms) & set(b.rooms) or set(a.qids) & set(b.qids):
                raise ValueError(f"Overlapping rooms or question IDs across splits: {folder}")
        if cube.seed in seeds:
            raise ValueError(f"Repeated seed {cube.seed}")
        seeds.add(cube.seed)
        runs.append(cubes)
    return runs


def measure_geometry(cubes, reader, manifest):
    # Process each distinct selected set once, in scan order for the depth cache.
    keys = sorted({views for cube in cubes.values() for views in cube.frames.values()})
    measurements = {}
    for scan, views in keys:
        if not 0 <= scan < len(manifest) or any(
            i < 0 or i >= len(manifest[scan]["frames"]) for i in views
        ):
            raise ValueError(f"Unknown scan or view IDs: {scan}, {views}")
        measurements[scan, views] = reader(scan, views)
    geometry = {}
    for split, cube in cubes.items():
        values = np.full(cube.score.shape[:3], np.nan)
        for i, qid in enumerate(cube.qids):
            for s in range(len(SELECTORS)):
                for j, k in enumerate(KS):
                    scan, views = cube.frames[qid, s, j]
                    if (
                        scan != cube.targets[qid][2]
                        or len(views) != k
                        or tuple(sorted(set(views))) != views
                    ):
                        raise ValueError(f"Invalid selected views: {qid}, {SELECTORS[s]}, {k}")
                    values[i, s, j] = measurements[scan, views]
        geometry[split] = values
    return geometry, measurements


def fit_rule(measurements, scores, bands):
    """Five columns in ascending alpha. Tied scores choose the lower alpha."""
    valid = np.isfinite(measurements)
    if not valid.any():
        return None
    fixed = int(scores[valid].mean(0).argmax())
    memberships = np.searchsorted(bands, measurements, side="left")
    choices, counts = [], []
    for band in range(3):
        members = valid & (memberships == band)
        counts.append(int(members.sum()))
        choices.append(int(scores[members].mean(0).argmax()) if members.any() else fixed)
    return fixed, choices, counts


def evaluate_cell(cube, measurements, s, j, t, cuts, fitted, measure):
    task = cube.tasks == t
    valid = task & np.isfinite(measurements)
    result = {"total": int(task.sum()), "depth_eligible": int(valid.sum()), "bands": []}
    # Missing validation depth leaves this task without a fitted rule.
    delta = np.full(len(task), np.nan)
    if fitted is None or not valid.any():
        return result, delta
    fixed, choices, _ = fitted
    scores = cube.score[valid, s, j, :] * 100
    membership = np.searchsorted(cuts, measurements[valid], side="left")
    chosen = np.asarray(choices)[membership]
    adjusted = scores[np.arange(len(scores)), chosen]
    reference = scores[:, fixed]
    delta[valid] = adjusted - reference
    result.update(
        fixed_score=reference.mean(), coverage_score=adjusted.mean(), gain_points=delta[valid].mean()
    )
    for band, label in enumerate(BANDS):
        mask = membership == band
        if mask.any():
            x = measurements[valid][mask]
            geometry_summary = (
                {"mean_surface_ratio": x.mean(), "mean_equivalent_views": KS[j] * x.mean()}
                if measure == "distinct-ratio"
                else {"mean_distinct_surface_voxels": x.mean()}
            )
            result["bands"].append(
                {
                    "band": label,
                    "questions": int(mask.sum()),
                    "rooms": len(set(cube.rooms[valid][mask])),
                    **geometry_summary,
                    "score_by_alpha": scores[mask].mean(0).tolist(),
                    "chosen_alpha": ALPHAS[choices[band]],
                    "gain_points": (adjusted[mask] - reference[mask]).mean(),
                }
            )
    return result, delta


def paired_gain(cube, deltas, draws, rng):
    """Cluster bootstrap for the equal-task, mean-seed gain at a fixed selector and K."""
    delta = np.mean(deltas, axis=0)
    valid = np.isfinite(delta)
    rooms, inverse = np.unique(cube.rooms[valid], return_inverse=True)
    sums = np.zeros((len(rooms), len(TASKS)))
    counts = np.zeros_like(sums)
    np.add.at(sums, (inverse, cube.tasks[valid]), delta[valid])
    np.add.at(counts, (inverse, cube.tasks[valid]), 1)
    out = {
        "questions": int(valid.sum()),
        "rooms": len(rooms),
        "gain_points": None,
        "ci95": None,
        "valid_draws": 0,
    }
    if not counts.sum(0).all():
        return out
    out["gain_points"] = (sums.sum(0) / counts.sum(0)).mean()
    weights = rng.multinomial(len(rooms), np.full(len(rooms), 1 / len(rooms)), size=draws)
    n = weights @ counts
    keep = n.min(1) > 0
    if keep.any():
        boot = ((weights[keep] @ sums) / n[keep]).mean(1)
        out.update(ci95=np.percentile(boot, [2.5, 97.5]).tolist(), valid_draws=int(keep.sum()))
    return out


def analyze(runs, geometry, measurements, draws, bootstrap_seed, measure):
    ref = runs[0]["selection"]
    rules, evaluations, gains = [], [], []
    rng = np.random.default_rng(bootstrap_seed)
    for s, selector in enumerate(SELECTORS):
        for j, k in enumerate(KS):
            unique = {ref.frames[qid, s, j] for qid in ref.qids}
            xs = [measurements[key] for key in sorted(unique) if measurements[key] is not None]
            cuts = np.quantile(xs, [1 / 3, 2 / 3]).tolist() if xs else []
            deltas = {split: [] for split in SPLITS[1:]}
            for cubes in runs:
                fit = cubes["selection"]
                split_delta = {sp: np.full(len(cubes[sp].qids), np.nan) for sp in deltas}
                for t, task in enumerate(TASKS):
                    mask = fit.tasks == t
                    setting = {"seed": fit.seed, "selector": selector, "k": k, "task": task}
                    fitted = fit_rule(geometry["selection"][mask, s, j], fit.score[mask, s, j], cuts)
                    rule = {
                        **setting,
                        "cutpoints": cuts,
                        "selection_view_sets_with_depth": len(xs),
                        "selection_total": int(mask.sum()),
                        "fixed_alpha": None,
                    }
                    if fitted:
                        fixed, choices, counts = fitted
                        rule.update(
                            fixed_alpha=ALPHAS[fixed],
                            band_alphas=[ALPHAS[i] for i in choices],
                            selection_questions_by_band=counts,
                        )
                    rules.append(rule)
                    for split in deltas:
                        c = cubes[split]
                        result, delta = evaluate_cell(
                            c, geometry[split][:, s, j], s, j, t, cuts, fitted, measure
                        )
                        evaluations.append({**setting, "split": split, **result})
                        split_delta[split][c.tasks == t] = delta[c.tasks == t]
                for sp, delta in split_delta.items():
                    deltas[sp].append(delta)
            for sp, ds in deltas.items():
                gains.append(
                    {
                        "split": sp,
                        "selector": selector,
                        "k": k,
                        **paired_gain(runs[0][sp], ds, draws, rng),
                    }
                )
    return {
        "alphas": ALPHAS,
        "bands": BANDS,
        "rules": rules,
        "evaluations": evaluations,
        "five_task_gains": gains,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("primary", "manifest", "root", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--voxel-m", type=float, default=0.05)
    p.add_argument(
        "--geometry",
        choices=["distinct-ratio", "distinct-voxels"],
        default="distinct-ratio",
        help="bin by redundancy-normalized coverage or absolute occupied surface voxel count",
    )
    p.add_argument("--metric", choices=["score", "vsi_score"], default="score")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    args = p.parse_args()
    if not np.isfinite(args.voxel_m) or args.voxel_m <= 0 or args.bootstrap <= 0:
        p.error("voxel size and bootstrap count must be positive")
    manifest = read_jsonl(args.manifest)
    manifest_sha = digest(args.manifest)
    runs = load_runs(args.primary, manifest_sha, args.metric)
    reader = surface_measure_reader(args.root, manifest, args.voxel_m, args.geometry)
    geometry, measurements = measure_geometry(runs[0], reader, manifest)
    for split, values in geometry.items():
        if not np.isfinite(values).any():
            p.error(f"No usable depth for the {split} split; check --root, depth PNGs and intrinsics")
    result = analyze(runs, geometry, measurements, args.bootstrap, args.seed, args.geometry)
    result.update(
        geometry_measure=args.geometry,
        voxel_m=args.voxel_m,
        metric=args.metric,
        manifest_sha=manifest_sha,
        checkpoints={r["selection"].seed: r["selection"].checkpoint for r in runs},
        bootstrap_draws=args.bootstrap,
        bootstrap_seed=args.seed,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print(f"Wrote {args.out} for {len(runs)} training seed(s)")


if __name__ == "__main__":
    main()
