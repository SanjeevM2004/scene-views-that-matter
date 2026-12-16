#!/usr/bin/env python3
"""Download and pack exactly the rooms used in the paper (data/splits.json): 200 train, 20 test, 15 new.

Runs, in order (each step is resumable, so this script can simply be re-run after an interruption):
  1. data/download_arkitscenes.py --video_ids <ids>          raw videos -> data/raw/arkitscenes/3dod/<split>/<vid>/
  2. data/build_room_packs.py --split <split> --video_ids <ids>   room packs -> data/processed/packs/<vid>/

  python data/prepare_paper_data.py                      # everything (~235 videos)
  python data/prepare_paper_data.py --groups test        # only the 20 test rooms (enough to evaluate)
  python data/prepare_paper_data.py --delete_raw         # delete each raw video once its pack is built
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPLIT_OF = {"train": "Training", "test": "Validation", "new": "Validation"}


def run(cmd: list[str]) -> None:
    print(">>", " ".join(cmd[:4]), f"... ({len(cmd) - 4} more args)" if len(cmd) > 4 else "", flush=True)
    subprocess.run(cmd, check=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--groups", default="train,test,new", help="comma-separated subset of train,test,new")
    p.add_argument("--workers", type=int, default=4, help="parallel downloads")
    p.add_argument("--delete_raw", action="store_true", help="delete raw videos after packing (saves ~90%% disk)")
    p.add_argument("--skip_download", action="store_true")
    args = p.parse_args()

    splits = json.loads((HERE / "splits.json").read_text())
    for group in args.groups.split(","):
        ids = splits[group]
        print(f"== {group}: {len(ids)} rooms ({SPLIT_OF[group]})", flush=True)
        if not args.skip_download:
            run([sys.executable, str(HERE / "download_arkitscenes.py"), "--workers", str(args.workers),
                 "--video_ids", *ids])
        run([sys.executable, str(HERE / "build_room_packs.py"), "--split", SPLIT_OF[group], "--video_ids", *ids]
            + (["--delete_raw"] if args.delete_raw else []))


if __name__ == "__main__":
    main()
