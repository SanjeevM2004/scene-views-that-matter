"""Paired effects, task curves, and a room-cluster bootstrap from prediction records."""

import argparse
from pathlib import Path

import numpy as np

from conditioning.data import ALPHAS, KS, SELECTORS, TASKS, write_json
from svs.data import read_jsonl


class Cube:
    """A complete question × selector × K × alpha score array for one seed and split."""

    def __init__(self, path, metric="score", split="test"):
        records = read_jsonl(path)
        if not records:
            raise ValueError(f"empty predictions: {path}")
        self.qids = sorted({r["qid"] for r in records})
        index = {q: i for i, q in enumerate(self.qids)}
        self.score = np.full((len(index), 2, 3, 5), np.nan)
        self.pred = np.full(self.score.shape, np.nan)
        self.tasks = np.full(len(index), -1)
        self.rooms, meta, frames = [""] * len(index), {}, {}
        self.checkpoint, self.seed = records[0]["checkpoint"], records[0]["seed"]
        self.targets = {}
        for r in records:
            if (
                r["split"] != split
                or r["control"] != "true"
                or r["mode"] != "mix"
                or r["output_length"] != 8
                or r["checkpoint"] != self.checkpoint
                or r["seed"] != self.seed
            ):
                raise ValueError(f"mixed run, split, control or architecture: {path}")
            q = r["qid"]
            group = (r["room"], r["type"], r["scan"], r["target"])
            if meta.setdefault(q, group) != group:
                raise ValueError(f"inconsistent metadata for {q}")
            self.targets[q] = group
            s, k, a = SELECTORS.index(r["selector"]), KS.index(r["k"]), ALPHAS.index(r["alpha"])
            i = index[q]
            views = (r["visual_scan"], tuple(r["views"]))
            if frames.setdefault((q, s, k), views) != views:
                raise ValueError(f"views changed across weights for {q}")
            if not np.isnan(self.score[i, s, k, a]) or not 0 <= r[metric] <= 1:
                raise ValueError(f"duplicate or invalid score for {q}")
            self.score[i, s, k, a] = r[metric]
            self.pred[i, s, k, a] = np.nan if r["prediction"] is None else r["prediction"]
            self.tasks[i] = TASKS.index(r["type"])
            self.rooms[i] = r["room"]
        if not np.isfinite(self.score).all() or len(set(self.tasks)) != 5:
            raise ValueError("incomplete paired conditions or missing task")
        self.frames = frames
        self.rooms = np.array(self.rooms)
        self.diag = {
            name: float(np.mean([r[name] for r in records])) for name in ("similarity", "min_norm")
        }
        self.diag["smallest_mixed_norm"] = min(r["min_norm"] for r in records)

    def task_means(self):
        return np.array([self.score[self.tasks == t].mean(axis=0) * 100 for t in range(5)])


def effects(means):
    """Last three dimensions are selector, budget and alpha; supports stacked replicates."""
    delta = means[..., -1] - means[..., 0]
    inter = delta[..., 1, :] - delta[..., 0, :]
    return np.concatenate((inter, (inter[..., -1] - inter[..., 0])[..., None]), axis=-1)


def report(paths, metric, reps, seed):
    cubes = [Cube(p, metric) for p in paths]
    first = cubes[0]
    if len({c.seed for c in cubes}) != len(paths):
        raise ValueError("duplicate training seed")
    for c in cubes[1:]:
        if c.targets != first.targets or c.frames != first.frames:
            raise ValueError("unpaired questions, labels or views across seeds")
    task_means = np.array([c.task_means() for c in cubes])
    by_seed = task_means.mean(1)
    overall = by_seed.mean(0)
    # Reuse the same room multiplicities for every condition and seed. Since the
    # question sets coincide, seed averaging commutes with the within-task mean.
    unique, room = np.unique(first.rooms, return_inverse=True)
    sums = np.zeros((len(unique), 5, 2, 3, 5))
    counts = np.zeros((len(unique), 5))
    av = np.mean([c.score for c in cubes], axis=0) * 100
    np.add.at(sums, (room, first.tasks), av)
    np.add.at(counts, (room, first.tasks), 1)
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(reps):
        w = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)))
        n = w @ counts
        if np.all(n):
            tm = np.einsum("r,rtska->tska", w, sums) / n[:, None, None, None]
            estimates.append(tm.mean(0))
    if not estimates:
        raise ValueError("no bootstrap replicate contained all five tasks")
    boot = np.array(estimates)
    lo, hi = np.percentile(effects(boot), [2.5, 97.5], axis=0)
    delta_ci = np.percentile(boot[..., -1] - boot[..., 0], [2.5, 97.5], axis=0)
    selector_ci = np.percentile(boot[:, 1] - boot[:, 0], [2.5, 97.5], axis=0)
    delta = overall[:, :, -1] - overall[:, :, 0]
    descriptive = []
    for si, s in enumerate(SELECTORS):
        for ki, k in enumerate(KS):
            for ti, task in enumerate(TASKS):
                mask = first.tasks == ti
                preds = np.stack([c.pred[mask, si, ki] for c in cubes])
                paired = np.isfinite(preds[..., 0]) & np.isfinite(preds[..., -1])
                change = (preds[..., 0] != preds[..., -1])[paired]
                descriptive.append(
                    {
                        "selector": s,
                        "k": k,
                        "task": task,
                        "questions": int(mask.sum()),
                        "scores": task_means[:, ti, si, ki].mean(0).tolist(),
                        "answer_change_rate": float(change.mean()) if change.size else None,
                        "valid_endpoint_pairs": int(change.size),
                    }
                )
    return {
        "metric": metric,
        "alphas": ALPHAS,
        "seeds": [c.seed for c in cubes],
        "rooms": len(unique),
        "questions": len(first.qids),
        "bootstrap_requested": reps,
        "bootstrap_valid": len(estimates),
        "endpoints": [
            {
                "selector": s,
                "k": k,
                "agnostic": overall[i, j, 0],
                "guided": overall[i, j, -1],
                "delta": delta[i, j],
                "ci95": delta_ci[:, i, j].tolist(),
            }
            for i, s in enumerate(SELECTORS)
            for j, k in enumerate(KS)
        ],
        "selection_effects": [
            {
                "k": k,
                "alpha": a,
                "mmr_minus_fps": overall[1, j, h] - overall[0, j, h],
                "ci95": selector_ci[:, j, h].tolist(),
            }
            for j, k in enumerate(KS)
            for h, a in enumerate(ALPHAS)
        ],
        "contrasts": [
            {"name": name, "points": point, "ci95": [l, h], "by_seed": ss.tolist()}
            for name, point, l, h, ss in zip(
                ("I(2)", "I(4) [primary]", "I(8)", "I(8)-I(2)"),
                effects(overall),
                lo,
                hi,
                effects(by_seed).T,
            )
        ],
        "task_interactions": {t: effects(task_means.mean(0)[i]).tolist() for i, t in enumerate(TASKS)},
        "curves": descriptive,
        "diagnostics_by_seed": [c.diag for c in cubes],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--metric", choices=["score", "vsi_score"], default="score")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = report(args.files, args.metric, args.bootstrap, args.seed)
    write_json(args.out, result)
    print(result["contrasts"][1])
