"""Manifest -> frozen DINOv2 features + arrays used by mvfp.data.FeatureStore (GPU).

Images are rotated upright (np.rot90 by the scan's rot_k) and resized with the
aspect ratio kept (256x192 -> 224x168, portrait 168x224, multiples of 14) - no
cropping. Saves CLS [N,V,768] and a 2x2-pooled patch grid [N,V,4,768] for
experiment 2.

  python scripts/extract_features.py --manifest data/arkit_manifest.jsonl \
      --image-root $DATA/3dod --out data/arkit_features
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mvfp import CLASSES  # noqa: E402

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class ScanImages(Dataset):
    def __init__(self, records, image_root: Path, long_side: int):
        self.records, self.root, self.long = records, image_root, long_side

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        rec = self.records[i]
        imgs = []
        for rel in rec["frames"]:
            im = np.asarray(Image.open(self.root / rel).convert("RGB"))
            im = np.rot90(im, rec["rot_k"]).copy()
            h, w = im.shape[:2]
            s = self.long / max(h, w)
            nh, nw = int(round(h * s / 14)) * 14, int(round(w * s / 14)) * 14
            im = np.asarray(Image.fromarray(im).resize((nw, nh), Image.BICUBIC), dtype=np.float32) / 255
            imgs.append(((im - MEAN) / STD).transpose(2, 0, 1))
        return torch.from_numpy(np.stack(imgs)), i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--image-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="facebook/dinov2-base")
    ap.add_argument("--long-side", type=int, default=224)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    from transformers import AutoModel  # heavy import only here

    records = [json.loads(l) for l in args.manifest.read_text().splitlines() if l.strip()]
    n, v = len(records), len(records[0]["frames"])
    print(f"{n} scans x {v} views", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModel.from_pretrained(args.model).to(device).eval()
    dim = model.config.hidden_size

    args.out.mkdir(parents=True, exist_ok=True)
    cls = np.lib.format.open_memmap(args.out / "cls.npy", "w+", np.float16, (n, v, dim))
    grid = np.lib.format.open_memmap(args.out / "patch2x2.npy", "w+", np.float16, (n, v, 4, dim))
    dl = DataLoader(ScanImages(records, args.image_root, args.long_side), batch_size=None,
                    num_workers=args.workers, pin_memory=True)
    with torch.no_grad(), torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        for step, (x, i) in enumerate(dl):
            x = x.to(device, non_blocking=True)
            out = model(pixel_values=x)
            hs = out.last_hidden_state                         # [V, 1+h*w, D], layer-normed
            gh, gw = x.shape[2] // 14, x.shape[3] // 14
            patches = hs[:, 1:].reshape(v, gh, gw, dim).permute(0, 3, 1, 2)
            pooled = F.adaptive_avg_pool2d(patches.float(), 2).flatten(2).transpose(1, 2)
            cls[i] = out.pooler_output.float().cpu().numpy()
            grid[i] = pooled.cpu().numpy()
            if step % 200 == 0:
                print(f"{step}/{n}", flush=True)
    cls.flush()
    grid.flush()

    np.save(args.out / "poses.npy", np.array([r["poses"] for r in records], dtype=np.float32))
    counts = np.array([r["counts"] for r in records], dtype=np.int32)
    np.save(args.out / "counts.npy", counts)
    np.save(args.out / "presence.npy", (counts > 0).astype(np.uint8))
    np.save(args.out / "vis.npy", np.array([r["vis"] for r in records], dtype=bool))
    meta = {
        "video_ids": [r["video_id"] for r in records], "folds": [r["fold"] for r in records],
        "visit_ids": [r["visit_id"] or r["video_id"] for r in records], "classes": CLASSES,
        "model": args.model, "long_side": args.long_side, "source": str(args.manifest),
    }
    (args.out / "meta.json").write_text(json.dumps(meta))
    print(f"saved features to {args.out}", flush=True)

    # How much of the (layer-normed) CLS variance fits in the model width d?
    # The scene encoder projects 768 -> d, so variance outside the top-d
    # directions is unrecoverable by any predictor.
    x = np.asarray(cls, dtype=np.float32).reshape(-1, dim)       # all views
    x = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6)
    x = x[np.random.default_rng(0).permutation(len(x))[:20000]]
    ev = np.linalg.svd(x - x.mean(0), compute_uv=False) ** 2
    ev = np.cumsum(ev) / ev.sum()
    print("CLS variance captured by top-d PCA directions: "
          + ", ".join(f"d={d}: {ev[d - 1]:.3f}" for d in (64, 128, 256, 384, 512) if d < min(dim, len(ev))), flush=True)
    if len(x) < 5 * dim:
        print(f"  (only {len(x)} vectors: estimates above are optimistic; rerun on the full set)", flush=True)


if __name__ == "__main__":
    main()
