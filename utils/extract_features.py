#!/usr/bin/env python3
"""Cache a model's frozen per-frame tokens for every room pack (eval/evaluate.py also does this on demand).

Writes  <pack>/feats_<token_cache>.npy   float16 (pool, D, Gh, Gw), e.g. (100, 384, 14, 18) for DINOv2-S/14

  python utils/extract_features.py                         # dinov2 (ViT-S/14)
  python utils/extract_features.py --model dinov2 --variant vitb14
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, so `utils` imports work
from models import get_model  # noqa: E402
from utils.features import ensure_tokens  # noqa: E402
from utils.paths import PACKS  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="dinov2")
    p.add_argument("--variant", default=None, help="model variant, e.g. vitb14 for dinov2")
    p.add_argument("--packs", type=Path, default=PACKS)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    warnings.filterwarnings("ignore")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = get_model(args.model, **({"variant": args.variant} if args.variant else {}))
    packs = sorted(d for d in args.packs.iterdir() if (d / ".complete").exists())
    ensure_tokens(model, packs, device, args.overwrite)
    return 0


if __name__ == "__main__":
    sys.exit(main())
