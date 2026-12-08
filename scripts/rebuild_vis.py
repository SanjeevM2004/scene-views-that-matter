"""Rebuild ONLY the per-view class visibility labels (vis.npy) after the obbAligned fix (CPU).

Keeps the existing manifest, view selection and features untouched (rerunning prep would reorder
the manifest). The old file is kept as vis_obb_old.npy. Class counts recomputed from the same
annotations must equal counts.npy, which checks that the row order matches.

  python scripts/rebuild_vis.py --manifest data/arkit_manifest.jsonl --root $DATA/3dod \
      --features data/arkit_features --workers 20
"""
import argparse
import json
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mvfp import CLASSES  # noqa: E402
from mvfp.poses import rot_z90  # noqa: E402
from prep_arkitscenes import read_boxes, read_pincam, visible  # noqa: E402


def scan_vis(item):
    """-> (counts [C], vis [V, C], mean fraction of boxes inside a view)."""
    rec, root = item
    rel = Path(rec["frames"][0])
    scan_dir = root / rel.parts[0] / rec["video_id"]
    ann = scan_dir / f"{rec['video_id']}_3dod_annotation.json"
    boxes = read_boxes(ann) if ann.exists() else []
    assert rec.get("up_axis", "+z") == "+z", rec["up_axis"]
    cls = np.array([CLASSES.index(b[0]) if b[0] in CLASSES else -1 for b in boxes], int)
    counts = np.bincount(cls[cls >= 0], minlength=len(CLASSES))
    corners = np.array([np.vstack([b[1], b[2]]) for b in boxes]) if boxes else None
    vis = np.zeros((len(rec["frames"]), len(CLASSES)), bool)
    frac = []
    for v, (frame, T) in enumerate(zip(rec["frames"], rec["poses"])):
        if corners is None:
            continue
        png = root / frame
        intr = read_pincam(png.parent.parent / "lowres_wide_intrinsics" / f"{png.stem}.pincam")
        T = np.array(T, float)
        T[:3, :3] = T[:3, :3] @ rot_z90(-rec["rot_k"])        # manifest pose is upright; intrinsics are raw
        seen = visible(corners, T, intr)
        frac.append(seen.mean())
        vis[v, cls[(cls >= 0) & seen]] = True
    return counts, vis, float(np.mean(frac)) if frac else np.nan


def visible_share(vis, presence, ks, reps=5, seed=0):
    """Share of (scan, present class) pairs seen by at least one of K random views."""
    rng = np.random.default_rng(seed)
    n, V = vis.shape[:2]
    out = {}
    for k in ks:
        hit = tot = 0
        for _ in range(reps):
            sel = rng.random((n, V)).argsort(1)[:, :k]
            seen = vis[np.arange(n)[:, None], sel].any(1)
            hit += (seen & presence).sum()
            tot += presence.sum()
        out[k] = round(float(hit / tot), 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    recs = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    meta = json.loads((args.features / "meta.json").read_text())
    assert [r["video_id"] for r in recs] == meta["video_ids"], "manifest order differs from the feature store"
    with Pool(args.workers) as pool:
        res = pool.map(scan_vis, [(r, args.root) for r in recs], chunksize=4)
    counts = np.stack([r[0] for r in res])
    vis = np.stack([r[1] for r in res])
    assert np.array_equal(counts, np.load(args.features / "counts.npy")), "counts differ: not the same labels"

    backup = args.features / "vis_obb_old.npy"
    if not backup.exists():
        shutil.copy(args.features / "vis.npy", backup)
    old = np.load(backup)
    np.save(args.features / "vis.npy", vis)

    presence = counts > 0
    test = np.array(meta["folds"]) == "Validation"
    report = {"scans": len(recs), "counts_identical": True,
              "mean_boxes_in_view_per_frame_new": round(float(np.nanmean([r[2] for r in res])), 3),
              "labels_changed_share": round(float((old != vis).mean()), 4)}
    for name, v in (("old", old), ("new", vis)):
        report[f"present_classes_visible_all_{name}"] = visible_share(v, presence, [2, 4, 8, 16])
        report[f"present_classes_visible_test_{name}"] = visible_share(v[test], presence[test], [2, 4, 8, 16])
    (args.features / "vis_rebuild_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
