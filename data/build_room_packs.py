#!/usr/bin/env python3
"""Stage 1 of the pipeline: turn each downloaded ARKitScenes video into a small "room pack".

A room pack is everything later stages need, so the raw video + mesh can be deleted:

  pool      : the 100 frames chosen by greedy voxel coverage, IN GREEDY ORDER
              (so "first k frames of the pool" = greedy k-view selection)
  poses     : camera-to-world rotation R (3x3), centre C, intrinsics fx fy cx cy per pool frame
  rgb/depth : the pool frames' PNGs (depth kept for later geometry priors; the probe ignores it)
  labels    : ground-truth voxels of the room, as seen by the pool
                occ  = mesh voxels seen by >= 1 pool frame            (label 1)
                free = voxels a pool depth ray passed through (empty) (label 0)
                anything else = never observed -> no label
  per-frame : which occ voxels and which free voxels each pool frame observes
              (lets us compute the geometry-only oracle O(k) for ANY subset of pool frames)

Layout:  data/processed/packs/<vid>/pack.npz, meta.json, rgb/*.png, depth/*.png

  python data/build_room_packs.py                         # all downloaded Validation videos
  python data/build_room_packs.py --split Training --delete_raw
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, so `utils` imports work
from utils.arkit import load_video, manifest_rows, read_ply_vertices  # noqa: E402
from utils.geometry import frame_voxels  # noqa: E402
from utils.paths import PACKS, RAW_3DOD as ROOT  # noqa: E402
from utils.selection import greedy, incidence  # noqa: E402
from utils.voxels import free_keys_of_frame, pack_keys, unpack_keys  # noqa: E402


def build(vid: str, split_dir: Path, out: Path, args, manifest: dict) -> dict:
    t0 = time.time()
    room = split_dir / vid
    frames_dir = room / f"{vid}_frames"
    names, R_c2w, C, intr = load_video(frames_dir, vid)
    mesh = room / f"{vid}_3dod_mesh.ply"

    # 1) visibility of mesh voxels in every frame -> greedy pool
    vox, _ = frame_voxels(frames_dir, mesh, names, R_c2w, C, intr, args.voxel,
                          args.dmin, args.dmax, args.tol_abs, args.tol_rel)
    M = incidence(vox)
    pool = greedy(M, min(args.pool, len(names)))

    # 2) occ labels = mesh voxels seen by the pool
    verts = read_ply_vertices(mesh)
    mesh_ijk = np.unique(np.floor(verts / args.voxel).astype(np.int64), axis=0)  # same order as frame_voxels
    mesh_keys = pack_keys(mesh_ijk)
    occ_mesh_idx = np.unique(np.concatenate([vox[i] for i in pool]))
    occ_keys = mesh_keys[occ_mesh_idx]  # sorted because mesh_keys is sorted
    occ_vis = [np.searchsorted(occ_mesh_idx, vox[i]) for i in pool]

    # 3) free labels = carved by pool depth rays, minus any mesh voxel
    fk = [free_keys_of_frame(frames_dir / "lowres_depth" / names[i], R_c2w[i], C[i], intr[i],
                             args.voxel, args.dmin, args.dmax, args.ray_stride) for i in pool]
    fk = [k[~np.isin(k, mesh_keys, assume_unique=True)] for k in fk]
    free_keys = np.unique(np.concatenate(fk))
    free_vis = [np.searchsorted(free_keys, k) for k in fk]

    def csr(lists):
        indptr = np.concatenate([[0], np.cumsum([len(x) for x in lists])]).astype(np.int64)
        return indptr, np.concatenate(lists).astype(np.int32)

    occ_ptr, occ_idx = csr(occ_vis)
    free_ptr, free_idx = csr(free_vis)
    centre = lambda keys: ((unpack_keys(keys) + 0.5) * args.voxel).astype(np.float32)

    out.mkdir(parents=True, exist_ok=True)
    pool_names = [names[i] for i in pool]
    np.savez_compressed(
        out / "pack.npz",
        names=np.array(pool_names), R_c2w=R_c2w[pool].astype(np.float32), C=C[pool].astype(np.float32),
        intr=intr[pool].astype(np.float32), voxel=np.float32(args.voxel),
        occ=centre(occ_keys), free=centre(free_keys),
        occ_vis_ptr=occ_ptr, occ_vis_idx=occ_idx, free_vis_ptr=free_ptr, free_vis_idx=free_idx)
    for sub in ("rgb", "depth"):
        (out / sub).mkdir(exist_ok=True)
    for n in pool_names:
        shutil.copy2(frames_dir / "lowres_wide" / n, out / "rgb" / n)
        shutil.copy2(frames_dir / "lowres_depth" / n, out / "depth" / n)

    row = manifest.get(vid, {})
    meta = {
        "video_id": vid, "split": row.get("split", split_dir.name), "space_group": row.get("space_group", vid),
        "sky_direction": row.get("sky_direction", "Up"), "n_frames_video": len(names), "pool_size": len(pool),
        "voxel": args.voxel, "n_occ": int(len(occ_keys)), "n_free": int(len(free_keys)),
        "pool_cov_of_all_frames": round(len(occ_keys) / M.shape[1], 4), "time_s": round(time.time() - t0, 1),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    (out / ".complete").touch()
    return meta


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="Validation")
    p.add_argument("--video_ids", nargs="+")
    p.add_argument("--pool", type=int, default=100, help="frames kept per room (greedy order)")
    p.add_argument("--voxel", type=float, default=0.10)
    p.add_argument("--dmin", type=float, default=0.1)
    p.add_argument("--dmax", type=float, default=5.0)
    p.add_argument("--tol_abs", type=float, default=0.02)
    p.add_argument("--tol_rel", type=float, default=0.02)
    p.add_argument("--ray_stride", type=int, default=4, help="pixel stride for free-space carving rays")
    p.add_argument("--out_dir", type=Path, default=PACKS)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--delete_raw", action="store_true",
                   help="after a pack is written, delete the raw video folder (frames + mesh) to save disk")
    args = p.parse_args()

    split_dir = ROOT / args.split
    vids = args.video_ids or sorted(d.name for d in split_dir.iterdir() if (d / ".complete").exists())
    manifest = manifest_rows()
    for i, vid in enumerate(vids, 1):
        out = args.out_dir / vid
        if (out / ".complete").exists() and not args.overwrite:
            print(f"[{i}/{len(vids)}] {vid}: pack exists, skip")
            continue
        try:
            m = build(vid, split_dir, out, args, manifest)
        except Exception as e:  # keep going; report at the end of the line
            print(f"[{i}/{len(vids)}] {vid}: FAILED {type(e).__name__}: {e}", flush=True)
            continue
        print(f"[{i}/{len(vids)}] {vid}: occ {m['n_occ']}, free {m['n_free']}, "
              f"pool covers {m['pool_cov_of_all_frames']:.3f} of all frames, {m['time_s']}s", flush=True)
        if args.delete_raw:
            shutil.rmtree(split_dir / vid)
    return 0


if __name__ == "__main__":
    sys.exit(main())
