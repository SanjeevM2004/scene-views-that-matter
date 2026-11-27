"""Manifest + ARKitScenes 3DOD boxes -> templated MC questions and per-view object visibility (CPU).

  python scripts/svs_make_questions.py --manifest data/arkit_manifest.jsonl --root $DATA/3dod \
      --out data/svs --workers 20

Writes
  data/svs/scenes.jsonl     one line per manifest scan: scan (manifest index), video_id, fold,
                            labels, corners [n,8,3], vis [32][n] (object in view frustum, no occlusion)
  data/svs/questions.jsonl  qid, scan, video_id, split (train/val/test), type, question, options,
                            answer_idx, answer_value, objects
Split: Training fold -> train / val (10% of scans, seeded); Validation fold -> test.
"""
import argparse
import json
import sys
from collections import Counter
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mvfp import CLASSES  # noqa: E402
from prep_arkitscenes import align_up, frame_ts, read_boxes, read_pincam, read_traj, visible  # noqa: E402
from svs.qa import Obj, make_questions  # noqa: E402


def scene_objects(rec, root: Path, box_scale: float):
    vid = rec["video_id"]
    scan_dir = root / rec["fold"] / vid
    ann = scan_dir / f"{vid}_3dod_annotation.json"
    boxes = read_boxes(ann, box_scale) if ann.exists() else []
    up = rec.get("up_axis", "+z")
    A = align_up(up[-1], -1.0 if up.startswith("-") else 1.0)
    objs = [Obj(lab, corners @ A.T) for lab, _, corners in boxes if lab in CLASSES]

    fdir = scan_dir / f"{vid}_frames"
    ts, poses = read_traj(fdir / "lowres_wide.traj")
    A4 = np.eye(4)
    A4[:3, :3] = A
    corners_all = np.array([np.vstack([o.centroid, o.corners]) for o in objs]) if objs else np.zeros((0, 9, 3))
    vis = []
    for rel in rec["frames"]:
        png = root / rel
        j = int(np.argmin(np.abs(ts - frame_ts(png, vid))))
        intr = read_pincam(fdir / "lowres_wide_intrinsics" / f"{png.stem}.pincam")
        vis.append(visible(corners_all, A4 @ poses[j], intr).tolist() if objs else [])
    return objs, vis


def process(item, args):
    idx, rec = item
    try:
        objs, vis = scene_objects(rec, args.root, args.box_scale)
    except Exception as e:  # noqa: BLE001
        return idx, None, f"{type(e).__name__}: {e}"
    rng = np.random.default_rng([args.seed, idx])
    qs = make_questions(objs, rng, per_type=args.per_type)
    scene = {"scan": idx, "video_id": rec["video_id"], "fold": rec["fold"], "labels": [o.label for o in objs],
             "corners": [np.round(o.corners, 4).tolist() for o in objs], "vis": vis}
    return idx, (scene, qs), None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("data/arkit_manifest.jsonl"))
    ap.add_argument("--root", type=Path, required=True, help="ARKitScenes 3dod root")
    ap.add_argument("--out", type=Path, default=Path("data/svs"))
    ap.add_argument("--per-type", type=int, default=3)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--box-scale", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    records = [json.loads(l) for l in args.manifest.read_text().splitlines() if l.strip()]
    items = list(enumerate(records))[: args.limit or None]
    rng = np.random.default_rng(args.seed)
    train_scans = [i for i, r in items if r["fold"] == "Training"]
    val_scans = set(rng.choice(train_scans, int(round(args.val_frac * len(train_scans))), replace=False).tolist()) \
        if train_scans else set()

    args.out.mkdir(parents=True, exist_ok=True)
    n_q, types, errors = Counter(), Counter(), []
    with Pool(args.workers) as pool, open(args.out / "scenes.jsonl", "w") as fs, \
            open(args.out / "questions.jsonl", "w") as fq:
        for idx, res, err in pool.imap(partial(process, args=args), items, chunksize=8):
            if err:
                errors.append((records[idx]["video_id"], err))
                continue
            scene, qs = res
            fs.write(json.dumps(scene) + "\n")
            split = "test" if records[idx]["fold"] == "Validation" else ("val" if idx in val_scans else "train")
            for n, q in enumerate(qs):
                q = {"qid": f"{scene['video_id']}_{n}", "scan": idx, "video_id": scene["video_id"], "split": split, **q}
                fq.write(json.dumps(q) + "\n")
                n_q[split] += 1
                types[q["type"]] += 1
    print(f"questions per split: {dict(n_q)}")
    print(f"questions per type: {dict(types)}")
    print(f"{len(errors)} scans failed", errors[:5])


if __name__ == "__main__":
    main()
