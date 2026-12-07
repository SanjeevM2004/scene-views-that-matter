"""Choose fixed weights on selection rooms, confirm the gate criterion, then replay on held-out rooms."""

import argparse
from pathlib import Path

import numpy as np

from conditioning.data import ALPHAS, write_json
from conditioning.report import Cube


def fit_rules(cube):
    scores = cube.task_means()  # task, selector, budget, alpha
    return [
        np.broadcast_to(scores.mean((0, 1, 2)).argmax(), scores.shape[:-1]),
        np.broadcast_to(scores.mean(0).argmax(-1), scores.shape[:-1]),
        scores.argmax(-1),
    ]


def score_rules(cube, rules):
    means = cube.task_means()
    return [float(np.take_along_axis(means, a[..., None], axis=-1).mean()) for a in rules]


def compare(selection, confirm, test=()):
    groups = [
        {c.seed: c for c in (Cube(path, split=s) for path in paths)}
        for s, paths in (("selection", selection), ("confirm", confirm), ("test", test))
    ]
    if any(len(g) != len(paths) for g, paths in zip(groups, (selection, confirm, test))):
        raise ValueError("duplicate seed in rule inputs")
    if set(groups[0]) != set(groups[1]) or (test and set(groups[0]) != set(groups[2])):
        raise ValueError("need matching training seeds")
    out, passes, hashes = [], 0, {}
    for seed, fitted in sorted(groups[0].items()):
        independent = groups[1][seed]
        heldout = groups[2].get(seed)
        splits = [fitted, independent] + ([heldout] if heldout else [])
        for i, c in enumerate(splits):
            if c.checkpoint != fitted.checkpoint or any(set(c.rooms) & set(d.rooms) for d in splits[:i]):
                raise ValueError("checkpoint mismatch or overlapping split rooms")
        rules = fit_rules(fitted)
        values = score_rules(independent, rules)
        passes += values[2] - values[1] >= 1.0
        hashes[str(seed)] = fitted.checkpoint
        out.append(
            {
                "seed": seed,
                "weights": [np.asarray(ALPHAS)[r].tolist() for r in rules],
                "confirmation": values,
                "heldout": score_rules(heldout, rules) if heldout else None,
            }
        )
    return {
        "rules": ["global", "selector_budget", "selector_budget_task"],
        "runs": out,
        "passing_seeds": int(passes),
        "train_gate": bool(len(out) == 3 and passes >= 2),
        "base_checkpoints": hashes,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("selection", "confirm", "test"):
        p.add_argument("--" + name, nargs="+", type=Path, required=name != "test", default=[])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    write_json(args.out, compare(args.selection, args.confirm, args.test))
