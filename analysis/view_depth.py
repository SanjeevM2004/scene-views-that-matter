#!/usr/bin/env python3
"""Show one ARKitScenes frame: RGB on the left, its depth on the right.

Raw depth PNGs look black in normal image viewers: they are uint16 millimetres
(a room is ~500-4000 mm out of a 0-65535 range). This script converts depth to
metres, stretches it to the frame's own near-far range, colours it, and rotates
both images upright using the video's sky_direction.

Give the frame in either way:
  python analysis/view_depth.py path/to/<video_id>_frames/lowres_wide/<video_id>_<ts>.png
  python analysis/view_depth.py path/to/<video_id>_frames/lowres_depth/<video_id>_<ts>.png
  python analysis/view_depth.py 42446535 --frame 179          # 179th frame (0-based, time order)
  python analysis/view_depth.py 42446535 --frame 200479.513   # frame by timestamp
Options:
  --out preview.png   save instead of opening a window
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, so `utils` imports work
from utils.arkit import ROT_K, sky_direction  # noqa: E402
from utils.paths import RAW_3DOD as ROOT  # noqa: E402



def resolve_frame(target: str, frame: str | None) -> tuple[Path, Path, str]:
    """Return (rgb_path, depth_path, video_id)."""
    p = Path(target)
    if p.suffix.lower() == ".png":  # a frame file was given
        if not p.exists():
            raise SystemExit(f"file not found: {p}")
        frames_dir, name = p.parent.parent, p.name
        vid = name.split("_")[0]
    else:  # a video id was given
        if frame is None:
            raise SystemExit("give --frame <index or timestamp> together with a video id")
        vid = target
        frames_dir = next((ROOT / s / vid / f"{vid}_frames" for s in ("Validation", "Training")
                           if (ROOT / s / vid / f"{vid}_frames").exists()), None)
        if frames_dir is None:
            raise SystemExit(f"video {vid} not found under {ROOT}")
        rgb_files = sorted((frames_dir / "lowres_wide").glob("*.png"),
                           key=lambda f: float(f.stem.split("_", 1)[1]))
        if "." in frame:  # timestamp
            name = f"{vid}_{frame}.png"
        else:  # index
            i = int(frame)
            if not 0 <= i < len(rgb_files):
                raise SystemExit(f"--frame {i} out of range (video has {len(rgb_files)} frames: 0..{len(rgb_files) - 1})")
            name = rgb_files[i].name
    rgb, depth = frames_dir / "lowres_wide" / name, frames_dir / "lowres_depth" / name
    for f in (rgb, depth):
        if not f.exists():
            raise SystemExit(f"missing: {f}")
    return rgb, depth, vid


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("target", help="path to a frame PNG, or a video id (then use --frame)")
    p.add_argument("--frame", help="frame index (e.g. 179) or timestamp (e.g. 200479.513)")
    p.add_argument("--out", type=Path, help="save to this PNG instead of opening a window")
    args = p.parse_args()

    if args.out:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rgb_path, depth_path, vid = resolve_frame(args.target, args.frame)
    sky = sky_direction(vid)
    k = ROT_K[sky]

    rgb = np.rot90(np.array(Image.open(rgb_path)), k)
    depth_m = np.rot90(np.array(Image.open(depth_path)).astype(np.float32) / 1000.0, k)
    valid = depth_m > 0
    lo, hi = np.percentile(depth_m[valid], [2, 98]) if valid.any() else (0.0, 1.0)

    fig, (ax_rgb, ax_d) = plt.subplots(1, 2, figsize=(11, 4.6))
    ax_rgb.imshow(rgb)
    ax_rgb.set_title("RGB frame")
    im = ax_d.imshow(np.where(valid, depth_m, np.nan), cmap="turbo", vmin=lo, vmax=hi)
    ax_d.set_title(f"Depth (ARKit LiDAR)  {depth_m[valid].min():.2f}-{depth_m[valid].max():.2f} m"
                   if valid.any() else "Depth: no valid pixels")
    fig.colorbar(im, ax=ax_d, fraction=0.046, pad=0.02, label="metres")
    for a in (ax_rgb, ax_d):
        a.axis("off")
    fig.suptitle(f"{rgb_path.name}   (sky_direction={sky}, shown upright)")
    fig.tight_layout()

    if args.out:
        fig.savefig(args.out, dpi=110)
        print(f"saved {args.out}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
