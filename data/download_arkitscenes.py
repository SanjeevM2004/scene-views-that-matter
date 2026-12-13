#!/usr/bin/env python3
"""Download the ARKitScenes 3DOD subset with a space-wise (visit-level) split.

What it does
  1. Fetches Apple's official 3DOD metadata (video_id, visit_id, sky_direction, fold).
  2. Builds a split where every capture of one physical space (visit_id) lands in the
     same split. The official split leaks one visit (381879) across Training/Validation;
     we move that whole visit to Validation.
  3. Downloads the selected videos (resumable, retried, parallel), extracts them safely,
     deletes the zips (unless --keep_zip), and writes a manifest CSV.

Each video ends up as
  <root>/3dod/<split>/<video_id>/
      <video_id>_3dod_annotation.json   3D oriented boxes (17 classes)
      <video_id>_3dod_mesh.ply          scene mesh
      <video_id>_frames/
          lowres_wide/*.png             RGB 256x192
          lowres_depth/*.png            depth uint16, millimetres
          lowres_wide_intrinsics/*.pincam   "w h fx fy cx cy"
          lowres_wide.traj              "ts ax ay az tx ty tz" (axis-angle, metres),
                                        WORLD-TO-CAMERA; invert for camera-to-world
Notes
  * 3DOD has no depth-confidence maps.
  * Images are stored rotated; `sky_direction` (in the manifest) says how to make them upright.

Examples
  python data/download_arkitscenes.py --dry_run                  # sizes only
  python data/download_arkitscenes.py --limit 5                  # 5 validation videos
  python data/download_arkitscenes.py --one_per_space --seed 0 --limit 20   # 20 different rooms
  python data/download_arkitscenes.py                            # all validation videos
  python data/download_arkitscenes.py --split Training --workers 8
  python data/download_arkitscenes.py --video_ids 41069025 42445173
"""
from __future__ import annotations

import argparse
import csv
import io
import os
import random
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE_URL = "https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/threedod"
METADATA_URL = f"{BASE_URL}/metadata.csv"
SPLITS = ("Training", "Validation")
CHUNK = 1 << 20  # 1 MiB
USER_AGENT = "scene-views-that-matter-downloader/1.0"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = PROJECT_ROOT / "data" / "raw" / "arkitscenes"
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "manifests" / "arkitscenes_3dod.csv"


# --------------------------------------------------------------------------- metadata / split
def fetch_text(url: str, retries: int = 3) -> str:
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read().decode("utf-8")
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == retries:
                raise
            print(f"  retry {attempt} for {url}: {e}", file=sys.stderr)
            time.sleep(2 * attempt)
    raise RuntimeError("unreachable")


def build_space_split(rows: list[dict]) -> list[dict]:
    """Assign `split` per visit_id so no physical space crosses splits.

    Rule: if any capture of a visit is in official Validation, the whole visit goes to
    Validation (keeps the zero-shot test set as large as possible). Videos without a
    visit_id are their own group.
    """
    folds_by_visit: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        if r["visit_id"] != "NA":
            folds_by_visit[r["visit_id"]].add(r["fold"])

    out = []
    for r in rows:
        group = r["visit_id"] if r["visit_id"] != "NA" else f"video_{r['video_id']}"
        folds = folds_by_visit.get(r["visit_id"], {r["fold"]})
        split = "Validation" if "Validation" in folds else "Training"
        out.append({**r, "space_group": group, "split": split,
                    "moved": "yes" if split != r["fold"] else "no"})
    return out


def load_metadata() -> list[dict]:
    text = fetch_text(METADATA_URL)
    rows = list(csv.DictReader(io.StringIO(text)))
    need = {"video_id", "visit_id", "sky_direction", "fold"}
    if not rows or not need.issubset(rows[0]):
        raise RuntimeError(f"Unexpected metadata columns: {list(rows[0]) if rows else 'empty'}")
    return build_space_split(rows)


# --------------------------------------------------------------------------- download / extract
def remote_size(url: str) -> int | None:
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as r:
            n = r.headers.get("Content-Length")
            return int(n) if n else None
    except urllib.error.URLError:
        return None


def download(url: str, dest: Path, retries: int = 5) -> None:
    """Resumable download to `dest` (via dest.part), verified against Content-Length."""
    part = dest.with_suffix(dest.suffix + ".part")
    total = remote_size(url)
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        headers = {"User-Agent": USER_AGENT}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=120) as r:
                mode = "ab" if (have and r.status == 206) else "wb"  # server ignored Range → restart
                with open(part, mode) as f:
                    shutil.copyfileobj(r, f, CHUNK)
            got = part.stat().st_size
            if total is not None and got != total:
                raise IOError(f"size mismatch {got} != {total}")
            part.replace(dest)
            return
        except urllib.error.HTTPError as e:
            if e.code == 416 and total is not None and have == total:  # already complete
                part.replace(dest)
                return
            if e.code == 404:
                raise
            err = e
        except (urllib.error.URLError, IOError, TimeoutError, ConnectionError) as e:
            err = e
        if attempt == retries:
            raise RuntimeError(f"download failed after {retries} tries: {err}")
        time.sleep(min(30, 2 ** attempt))


def safe_extract(zip_path: Path, dest_dir: Path) -> None:
    """Extract, refusing any member that would land outside dest_dir (zip-slip)."""
    dest_dir = dest_dir.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        bad = zf.testzip()
        if bad is not None:
            raise IOError(f"corrupt member in zip: {bad}")
        for m in zf.infolist():
            target = (dest_dir / m.filename).resolve()
            if not str(target).startswith(str(dest_dir) + os.sep) and target != dest_dir:
                raise IOError(f"unsafe path in zip: {m.filename}")
        zf.extractall(dest_dir)


def process_video(row: dict, root: Path, keep_zip: bool, min_free_gb: float) -> str:
    vid, official = row["video_id"], row["fold"]
    split_dir = root / "3dod" / row["split"]
    video_dir = split_dir / vid
    done_flag = video_dir / ".complete"
    if done_flag.exists():
        return "already present"

    free_gb = shutil.disk_usage(split_dir if split_dir.exists() else root).free / 1e9
    if free_gb < min_free_gb:
        raise RuntimeError(f"only {free_gb:.1f} GB free (< {min_free_gb} GB); stopping")

    zip_dir = root / "_zips"
    zip_dir.mkdir(parents=True, exist_ok=True)
    zip_path = zip_dir / f"{vid}.zip"
    if not zip_path.exists():
        download(f"{BASE_URL}/{official}/{vid}.zip", zip_path)  # URL uses the OFFICIAL fold

    split_dir.mkdir(parents=True, exist_ok=True)
    if video_dir.exists():  # partial earlier extraction
        shutil.rmtree(video_dir)
    safe_extract(zip_path, split_dir)  # zip already contains the <vid>/ folder
    if not (video_dir / f"{vid}_frames" / "lowres_wide.traj").exists():
        raise IOError("extracted video is missing lowres_wide.traj")
    done_flag.write_text("ok\n")
    if not keep_zip:
        zip_path.unlink()
    return "downloaded"


# --------------------------------------------------------------------------- main
def select_rows(rows: list[dict], args) -> list[dict]:
    if args.video_ids:
        wanted = set(args.video_ids)
        sel = [r for r in rows if r["video_id"] in wanted]
        missing = wanted - {r["video_id"] for r in sel}
        if missing:
            print(f"warning: unknown video ids ignored: {sorted(missing)}", file=sys.stderr)
    else:
        sel = [r for r in rows if r["split"] == args.split]
    sel.sort(key=lambda r: r["video_id"])
    if args.one_per_space:  # one random capture per physical space -> more diverse scenes
        rng = random.Random(args.seed)
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in sel:
            groups[r["space_group"]].append(r)
        sel = [rng.choice(groups[g]) for g in sorted(groups)]
    if args.seed is not None:  # random (but reproducible) subset instead of the first N ids
        random.Random(args.seed).shuffle(sel)
    return sel[: args.limit] if args.limit else sel


def write_manifest(rows: list[dict], status: dict[str, str], path: Path, root: Path) -> None:
    """One row per 3DOD video. status: done | failed: ... | not_downloaded (checked on disk)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["video_id", "visit_id", "space_group", "sky_direction", "fold", "split", "moved", "status"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            s = status.get(r["video_id"], "")
            if not s.startswith("failed"):
                done = (root / "3dod" / r["split"] / r["video_id"] / ".complete").exists()
                s = "done" if done else "not_downloaded"
            w.writerow({**r, "status": s})


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=SPLITS, default="Validation",
                   help="our space-wise split to download (default: Validation = zero-shot test set)")
    p.add_argument("--video_ids", nargs="+", help="download only these video ids (overrides --split)")
    p.add_argument("--limit", type=int, default=0, help="download at most N videos (0 = all)")
    p.add_argument("--one_per_space", action="store_true", help="keep one random capture per physical space")
    p.add_argument("--seed", type=int, default=None, help="random, reproducible selection (default: first N by id)")
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT, help=f"download root (default: {DEFAULT_ROOT})")
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--workers", type=int, default=4, help="parallel downloads")
    p.add_argument("--keep_zip", action="store_true", help="keep zips after extraction")
    p.add_argument("--min_free_gb", type=float, default=20.0, help="stop if free disk falls below this")
    p.add_argument("--dry_run", action="store_true", help="print counts and total size, download nothing")
    args = p.parse_args()

    print("Fetching metadata ...")
    rows = load_metadata()
    n_moved = sum(r["moved"] == "yes" for r in rows)
    by_split = defaultdict(int)
    for r in rows:
        by_split[r["split"]] += 1
    print(f"  {len(rows)} videos | space-wise split: {dict(by_split)} | moved to keep spaces together: {n_moved}")

    sel = select_rows(rows, args)
    print(f"Selected {len(sel)} videos.")
    if not sel:
        return 1

    if args.dry_run:
        with ThreadPoolExecutor(16) as ex:
            sizes = list(ex.map(lambda r: remote_size(f"{BASE_URL}/{r['fold']}/{r['video_id']}.zip"), sel))
        known = [s for s in sizes if s]
        print(f"  total download ~ {sum(known) / 1e9:.1f} GB "
              f"({len(known)}/{len(sel)} sizes known; extracted size is similar, PNGs are already compressed)")
        return 0

    args.root.mkdir(parents=True, exist_ok=True)
    status: dict[str, str] = {}
    t0 = time.time()
    with ThreadPoolExecutor(max(1, args.workers)) as ex:
        futs = {ex.submit(process_video, r, args.root, args.keep_zip, args.min_free_gb): r["video_id"] for r in sel}
        for i, fut in enumerate(as_completed(futs), 1):
            vid = futs[fut]
            try:
                status[vid] = fut.result()
            except Exception as e:  # keep going; record failure
                status[vid] = f"failed: {e}"
            print(f"[{i}/{len(sel)}] {vid}: {status[vid]}  ({time.time() - t0:.0f}s)", flush=True)
            write_manifest(rows, status, args.manifest, args.root)  # update as we go

    n_fail = sum(s.startswith("failed") for s in status.values())
    print(f"Done. ok={len(sel) - n_fail} failed={n_fail}. Manifest: {args.manifest}")
    if n_fail:
        print("Re-run the same command to retry failures (finished videos are skipped).")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
