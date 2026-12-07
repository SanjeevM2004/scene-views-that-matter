"""Post-hoc ARKitScenes depth diagnostic for paired counting and size predictions."""

import argparse
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from conditioning.data import TASKS, write_json, write_rows
from mvfp.poses import rot_z90
from svs.data import read_jsonl


def frame_voxels(root, scene, view, size):
    rgb = root / scene["frames"][view]
    folder = rgb.parent.parent
    try:
        with Image.open(folder / "lowres_depth" / rgb.name) as image:
            depth = np.array(image, dtype=float) / 1000.0
        w, h, fx, fy, cx, cy = np.loadtxt(
            folder / "lowres_wide_intrinsics" / (rgb.stem + ".pincam")
        ).ravel()[:6]
    except FileNotFoundError:
        return None
    height, width = depth.shape
    v, u = np.nonzero((depth > 0) & (depth <= 5))
    if len(v) == 0:
        return None
    z = depth[v, u]
    xyz = np.stack(((u * w / width - cx) * z / fx, (v * h / height - cy) * z / fy, z), axis=1)
    pose = np.array(scene["poses"][view])
    raw_rotation = pose[:3, :3] @ rot_z90(-scene["rot_k"])
    vox = np.floor((xyz @ raw_rotation.T + pose[:3, 3]) / size).astype(np.int32)
    # Byte keys avoid per-pixel Python tuples and retain signed voxel coordinates.
    keys = np.ascontiguousarray(vox).view("V12").ravel()
    return set(np.unique(keys).tolist())


def surface_measure_reader(root, manifest, voxel_m, measure):
    @lru_cache(maxsize=32)
    def voxels(scan, view):
        return frame_voxels(root, manifest[scan], view, voxel_m)

    @lru_cache(maxsize=4096)
    def measure_views(scan, views):
        sets = [voxels(scan, view) for view in views]
        if any(s is None for s in sets):
            return None
        distinct = len(set.union(*sets))
        if measure == "distinct-voxels":
            return distinct
        return distinct / sum(map(len, sets))

    return measure_views


def coverage(args):
    if args.voxel_m <= 0:
        raise ValueError("voxel size must be positive")
    manifest = read_jsonl(args.manifest)
    pairs = defaultdict(dict)
    for path in args.files:
        for r in read_jsonl(path):
            if r["split"] != "test" or r["control"] != "true":
                raise ValueError("use true-question held-out predictions")
            if r["type"] not in TASKS[:2] or r["alpha"] not in (0, 1):
                continue
            key = (
                r["visual_scan"],
                tuple(r["views"]),
                r["qid"],
                r["type"],
                r["selector"],
                r["k"],
                r["seed"],
            )
            if r["alpha"] in pairs[key]:
                raise ValueError("duplicate endpoint")
            pairs[key][r["alpha"]] = r["score"]

    ratio = surface_measure_reader(args.root, manifest, args.voxel_m, "distinct-ratio")
    rows, missing = [], 0
    strata = defaultdict(list)
    for (scan, views, qid, task, sel, k, seed), ends in sorted(pairs.items()):
        if set(ends) != {0, 1}:
            raise ValueError("unpaired coverage endpoint")
        surface = ratio(scan, views)
        if surface is None:
            missing += 1
            continue
        delta = 100 * (ends[1] - ends[0])
        rows.append(
            {
                "scan": scan,
                "views": views,
                "qid": qid,
                "type": task,
                "selector": sel,
                "k": k,
                "seed": seed,
                "distinct_surface_ratio": surface,
                "delta": delta,
            }
        )
        strata[task, sel, k, seed].append((surface, delta))
    bins = []
    for (task, sel, k, seed), values in strata.items():
        x, y = np.array(values).T
        low, high = np.quantile(x, [1 / 3, 2 / 3])
        for name, mask in zip(
            ("lower", "middle", "upper"), (x <= low, (x > low) & (x <= high), x > high)
        ):
            if mask.any():
                bins.append(
                    {
                        "task": task,
                        "selector": sel,
                        "k": k,
                        "seed": seed,
                        "ratio_tertile": name,
                        "n": int(mask.sum()),
                        "mean_ratio": x[mask].mean(),
                        "mean_delta": y[mask].mean(),
                    }
                )
    write_rows(args.out, rows)
    write_json(
        args.out.with_suffix(".summary.json"),
        {
            "voxel_m": args.voxel_m,
            "excluded_missing_depth": missing,
            "paired_records": len(rows),
            "by_coverage": bins,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+", type=Path)
    for name in ("root", "manifest", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--voxel-m", type=float, default=0.05)
    coverage(p.parse_args())
