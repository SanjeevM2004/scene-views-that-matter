"""Per-instance object labels for the query probes (CPU): class, 3D centre, size, per-view visibility.

Uses the same boxes (obbAligned) and frustum test as rebuild_vis.py, in the manifest's world frame,
and keeps the feature-store row order. Per-class instance counts must equal counts.npy.

Writes <features>/boxes.npz:
  cls   [N, M] int16   class index, -1 = padding (only the 17 classes are kept)
  cent  [N, M, 3] f32  box centre, world frame (metres)
  size  [N, M, 3] f32  box edge lengths (metres)
  ivis  [N, V, M] bool instance inside view v's frustum (no occlusion test)

  python scripts/extract_boxes.py --manifest data/arkit_manifest.jsonl --root $DATA/3dod \
      --features data/arkit_features --workers 20
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mvfp import CLASSES  # noqa: E402
from mvfp.poses import rot_z90  # noqa: E402
from prep_arkitscenes import read_boxes, read_pincam, visible  # noqa: E402


def scan_boxes(item):
    rec, root = item
    rel = Path(rec["frames"][0])
    ann = root / rel.parts[0] / rec["video_id"] / f"{rec['video_id']}_3dod_annotation.json"
    assert rec.get("up_axis", "+z") == "+z", rec["up_axis"]          # world frame = annotation frame
    boxes = [b for b in (read_boxes(ann) if ann.exists() else []) if b[0] in CLASSES]
    cls = np.array([CLASSES.index(b[0]) for b in boxes], np.int16)
    cent = np.array([b[1] for b in boxes], np.float32).reshape(-1, 3)
    corners = np.array([b[2] for b in boxes], np.float64).reshape(-1, 8, 3)
    # read_boxes orders corners by sign bits (i, j, k): edges are corners 4-0, 2-0, 1-0
    size = np.stack([np.linalg.norm(corners[:, a] - corners[:, 0], axis=1) for a in (4, 2, 1)], 1).astype(np.float32)
    ivis = np.zeros((len(rec["frames"]), len(boxes)), bool)
    if boxes:
        pts = np.concatenate([cent[:, None].astype(np.float64), corners], 1)   # centre + 8 corners, as in prep
        for v, (frame, T) in enumerate(zip(rec["frames"], rec["poses"])):
            png = root / frame
            intr = read_pincam(png.parent.parent / "lowres_wide_intrinsics" / f"{png.stem}.pincam")
            T = np.array(T, float)
            T[:3, :3] = T[:3, :3] @ rot_z90(-rec["rot_k"])            # manifest pose is upright; intrinsics raw
            ivis[v] = visible(pts, T, intr)
    return cls, cent, size.reshape(-1, 3), ivis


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
        res = pool.map(scan_boxes, [(r, args.root) for r in recs], chunksize=4)
    N, V, M = len(res), len(recs[0]["frames"]), max(len(r[0]) for r in res)
    cls = np.full((N, M), -1, np.int16)
    cent = np.zeros((N, M, 3), np.float32)
    size = np.zeros((N, M, 3), np.float32)
    ivis = np.zeros((N, V, M), bool)
    for i, (c, p, s, v) in enumerate(res):
        n = len(c)
        cls[i, :n], cent[i, :n], size[i, :n], ivis[i, :, :n] = c, p, s, v
    counts = np.stack([np.bincount(c[c >= 0], minlength=len(CLASSES)) for c in cls])
    assert np.array_equal(counts, np.load(args.features / "counts.npy")), "instance counts differ from counts.npy"
    np.savez_compressed(args.features / "boxes.npz", cls=cls, cent=cent, size=size, ivis=ivis)
    single = (counts == 1)
    print(json.dumps({"scans": N, "max_objects": M, "objects": int((cls >= 0).sum()),
                      "single_instance_objects": int(single.sum()),
                      "median_size_m": np.median(size[cls >= 0], 0).round(2).tolist(),
                      "instances_in_view_per_frame": round(float(ivis.sum() / max(1, (cls >= 0).sum()) / V), 3)}))


if __name__ == "__main__":
    main()
