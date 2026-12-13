"""Run a model's frozen per-frame encoder on a room pack's pool frames and cache the tokens.

Frames are rotated upright (sky_direction) before encoding, because backbones expect upright images.
The token grid is rotated BACK, so token (i, j) lines up with the original pixel grid and intrinsics.

  <pack>/feats_<model.token_cache>.npy   float16 (P, D, Gh, Gw), e.g. (100, 384, 14, 18) for DINOv2-S/14
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from utils.arkit import ROT_K


def load_pool_images(pack: Path) -> tuple[np.ndarray, int]:
    """Pool RGB frames, upright: (P, H, W, 3) uint8, and the rot90 count k used to make them upright."""
    meta = json.loads((pack / "meta.json").read_text())
    k = ROT_K.get(meta.get("sky_direction", "Up"), 0)
    names = np.load(pack / "pack.npz")["names"]
    imgs = np.stack([np.rot90(np.asarray(Image.open(pack / "rgb" / n).convert("RGB")), k) for n in names])
    return imgs, k


@torch.no_grad()
def encode_pack(model, pack: Path, device: str, batch: int = 25) -> np.ndarray:
    """(P, D, Gh, Gw) float16 tokens of all pool frames, in sensor orientation."""
    imgs, k = load_pool_images(pack)
    out = []
    for s in range(0, len(imgs), batch):
        x = torch.from_numpy(imgs[s:s + batch].copy()).to(device).permute(0, 3, 1, 2).float() / 255
        t = model.encode(x)                        # (B, D, Gh, Gw), upright
        out.append(torch.rot90(t, -k, dims=(2, 3)).half().cpu())   # back to sensor orientation
    return torch.cat(out).numpy()


def ensure_tokens(model, packs: list[Path], device: str, overwrite: bool = False) -> None:
    """Make sure every pack has feats_<model.token_cache>.npy (computes only the missing ones)."""
    if not model.token_cache:
        return
    todo = [p for p in packs if overwrite or not (p / f"feats_{model.token_cache}.npy").exists()]
    for i, pack in enumerate(todo, 1):
        feats = encode_pack(model, pack, device)
        np.save(pack / f"feats_{model.token_cache}.npy", feats)
        print(f"  tokens [{i}/{len(todo)}] {pack.name}: {feats.shape}", flush=True)
