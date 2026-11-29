"""Exp1b step 1: fetch depth for a pilot subset of scans (CPU node, no GPU).

The exp1 download kept only RGB, poses, intrinsics and boxes. This re-downloads each
pilot scan's 3DOD zip to node-local tmp and extracts ONLY what exp1b needs for the
32 manifest views: lowres_depth/<frame>.png and confidence/<frame>.png (plus the
room mesh with --with-mesh). The zip is deleted afterwards. Resumable: scans whose
depth files all exist are skipped.

Writes --list-out: the pilot subset of the manifest (same record format), used as
--manifest by exp1b_depth_check.py and exp1b_coverage.py.

  python scripts/exp1b_fetch_depth.py --manifest data/arkit_manifest.jsonl --root $DATA/3dod \
      --n-train 200 --n-val 100 --list-out data/exp1b/pilot.jsonl --workers 16
"""
import argparse
import json
import shutil
import sys
import tempfile
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mvfp.depth import frame_paths  # noqa: E402

URL = "https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/threedod"


def scan_fold_dir(rec) -> str:
    """Directory fold ('Training'/'Validation') from the manifest frame path."""
    return Path(rec["frames"][0]).parts[0]


def select_pilot(records, n_train: int, n_val: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    out = []
    for fold, n in (("Training", n_train), ("Validation", n_val)):
        pool = [r for r in records if scan_fold_dir(r) == fold]
        idx = rng.permutation(len(pool))[:n]
        out += [pool[i] for i in sorted(idx)]
    return out


def wanted(rec, root: Path, with_mesh: bool) -> dict:
    """zip-member suffix -> destination path, for every file this scan needs."""
    out = {}
    for rel in rec["frames"]:
        p = frame_paths(root, rel)
        out[f"lowres_depth/{p['depth'].name}"] = p["depth"]
        out[f"confidence/{p['conf'].name}"] = p["conf"]
    if with_mesh:
        vid = rec["video_id"]
        out[f"{vid}/{vid}_3dod_mesh.ply"] = root / scan_fold_dir(rec) / vid / f"{vid}_3dod_mesh.ply"
    return out


def is_done(rec, root: Path, with_mesh: bool) -> bool:
    need = wanted(rec, root, with_mesh)
    return all(dst.is_file() for key, dst in need.items() if not key.startswith("confidence/"))


def extract_members(zip_path: Path, rec, root: Path, with_mesh: bool) -> dict:
    """Extract the needed members (matched by their last two path components)."""
    need = wanted(rec, root, with_mesh)
    found = {k: 0 for k in ("depth", "conf", "mesh")}
    with zipfile.ZipFile(zip_path) as zf:
        by_suffix = {"/".join(n.split("/")[-2:]): n for n in zf.namelist() if not n.endswith("/")}
        for key, dst in need.items():
            member = by_suffix.get(key)
            if member is None:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(dst.suffix + ".part")
            with zf.open(member) as src, open(tmp, "wb") as f:
                shutil.copyfileobj(src, f)
            tmp.replace(dst)
            found["depth" if key.startswith("lowres_depth/") else "conf" if key.startswith("confidence/") else "mesh"] += 1
    return found


def fetch_one(rec, args) -> dict:
    vid, fold = rec["video_id"], scan_fold_dir(rec)
    if is_done(rec, args.root, args.with_mesh):
        return {"video_id": vid, "status": "skipped"}
    tmpdir = Path(tempfile.mkdtemp(prefix="ark1b.", dir=args.tmp))
    try:
        zpath = tmpdir / f"{vid}.zip"
        for attempt in range(3):
            try:
                with urllib.request.urlopen(f"{URL}/{fold}/{vid}.zip", timeout=120) as r, open(zpath, "wb") as f:
                    shutil.copyfileobj(r, f)
                break
            except Exception as e:  # noqa: BLE001 - retry, then report
                if attempt == 2:
                    return {"video_id": vid, "status": "error", "error": f"download: {e}"}
                time.sleep(5)
        found = extract_members(zpath, rec, args.root, args.with_mesh)
        n = len(rec["frames"])
        status = "ok" if found["depth"] == n else "incomplete"
        return {"video_id": vid, "status": status, **found, "n_frames": n}
    except Exception as e:  # noqa: BLE001
        return {"video_id": vid, "status": "error", "error": f"{type(e).__name__}: {e}"}
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True, help="$DATA/3dod (same root the manifest paths are relative to)")
    ap.add_argument("--n-train", type=int, default=200)
    ap.add_argument("--n-val", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--list-out", type=Path, default=Path("data/exp1b/pilot.jsonl"))
    ap.add_argument("--with-mesh", action="store_true", help="also extract the room mesh (for a later 3D probe)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--tmp", default="/tmp", help="node-local scratch for zips (not NFS)")
    args = ap.parse_args()

    records = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    pilot = select_pilot(records, args.n_train, args.n_val, args.seed)
    args.list_out.parent.mkdir(parents=True, exist_ok=True)
    args.list_out.write_text("".join(json.dumps(r) + "\n" for r in pilot))
    print(f"pilot: {len(pilot)} scans ({sum(scan_fold_dir(r) == 'Training' for r in pilot)} Training, "
          f"{sum(scan_fold_dir(r) == 'Validation' for r in pilot)} Validation) -> {args.list_out}", flush=True)

    t0, results = time.time(), []
    with ThreadPoolExecutor(args.workers) as ex:
        for i, res in enumerate(ex.map(lambda r: fetch_one(r, args), pilot), 1):
            results.append(res)
            if res["status"] not in ("ok", "skipped"):
                print("  ", res, flush=True)
            if i % 20 == 0 or i == len(pilot):
                print(f"[{i}/{len(pilot)}] {time.time() - t0:.0f}s", flush=True)
    status_path = args.list_out.with_name("fetch_status.jsonl")
    status_path.write_text("".join(json.dumps(r) + "\n" for r in results))
    counts = {s: sum(r["status"] == s for r in results) for s in ("ok", "skipped", "incomplete", "error")}
    no_conf = sum(1 for r in results if r["status"] == "ok" and r["conf"] == 0)
    print(f"done in {time.time() - t0:.0f}s: {counts}; scans without confidence maps: {no_conf}")
    print(f"status per scan: {status_path}")


if __name__ == "__main__":
    main()
