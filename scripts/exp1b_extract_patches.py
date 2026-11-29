"""Exp1b step 2a: frozen DINOv2 patch features + cell rays for the pilot scans (CPU or GPU).

Images are made upright (np.rot90 by rot_k) and resized to 224x168 / 168x224, exactly as
extract_features.py does. The 16x12 (or 12x16) DINOv2 patch grid is average-pooled 2x2 to
the 8x6 (6x8) cell grid used by exp1b_coverage.py (32x32 raw pixels per cell).

Writes to --out:
  patches.npy [N, V, 48, 768] float16   pooled last-layer patch tokens (layer-normed)
  rays.npy    [N, V, 48, 6]   float32   world ray (origin, unit direction) through each cell centre
  meta.json   video_ids (same order as the manifest), grid shape per scan, model

  python scripts/exp1b_extract_patches.py --manifest data/exp1b/pilot.jsonl --image-root $DATA/3dod \
      --out data/exp1b/features
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_features import MEAN, STD, load_scan  # noqa: E402
from mvfp.depth import cell_rays, frame_paths, read_pincam, unrotate_pose  # noqa: E402


def scan_rays(rec, root: Path) -> np.ndarray:
    out = []
    for rel, T in zip(rec["frames"], rec["poses"]):
        w, h, fx, fy, cx, cy = read_pincam(frame_paths(root, rel)["pincam"])
        out.append(cell_rays((fx, fy, cx, cy), unrotate_pose(T, rec["rot_k"]), h, w, rec["rot_k"]))
    return np.stack(out).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--image-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/exp1b/features"))
    ap.add_argument("--model", default="facebook/dinov2-base")
    ap.add_argument("--long-side", type=int, default=224)
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    recs = [json.loads(line) for line in args.manifest.read_text().splitlines() if line.strip()]
    n, v = len(recs), len(recs[0]["frames"])
    from transformers import AutoModel
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModel.from_pretrained(args.model).to(device).eval()
    dim = model.config.hidden_size
    args.out.mkdir(parents=True, exist_ok=True)
    patches = np.lib.format.open_memmap(args.out / "patches.npy", "w+", np.float16, (n, v, 48, dim))
    rays = np.zeros((n, v, 48, 6), np.float32)
    grids = []
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    t0 = time.time()
    print(f"{n} scans x {v} views on {device}", flush=True)
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        for i, rec in enumerate(recs):
            x = torch.from_numpy(load_scan(rec, args.image_root, args.long_side)).to(device)
            x = (x.permute(0, 3, 1, 2).float().div_(255) - mean) / std
            hs = model(pixel_values=x).last_hidden_state
            gh, gw = x.shape[2] // 14, x.shape[3] // 14
            p = hs[:, 1:].reshape(v, gh, gw, dim).permute(0, 3, 1, 2).float()
            p = F.adaptive_avg_pool2d(p, (gh // 2, gw // 2))                 # [V, D, rows, cols]
            assert p.shape[2] * p.shape[3] == 48, p.shape
            patches[i] = p.flatten(2).transpose(1, 2).cpu().numpy()       # row-major cells
            rays[i] = scan_rays(rec, args.image_root)
            grids.append([int(p.shape[2]), int(p.shape[3])])
            if i % 25 == 0 or i == n - 1:
                print(f"[{i + 1}/{n}] {time.time() - t0:.0f}s", flush=True)
    patches.flush()
    np.save(args.out / "rays.npy", rays)
    (args.out / "meta.json").write_text(json.dumps({
        "video_ids": [r["video_id"] for r in recs], "grids": grids, "model": args.model,
        "long_side": args.long_side, "source": str(args.manifest)}))
    print(f"saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
