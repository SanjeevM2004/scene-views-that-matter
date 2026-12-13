"""Datasets and loaders over room packs (torch.utils.data), for training and inspecting models.

Two views of the same data:

  FrameDataset   one item = ONE IMAGE (a pool frame)            -> loader of frames
  RoomDataset    one item = ONE ROOM with view sets of it       -> loader of rooms (used for training)

Every image has an id  image_id = "<video_id>/<frame file name>"  (e.g. "40753679/40753679_2048.123.png"),
so any token, view or prediction can be traced back to the exact frame it came from.

What is ground truth and who may use it
  model training (eval/train.py)   tokens, cameras, image ids, space_group.   NO labels (self-supervised).
  probe fitting  (eval/probe.py)   + labels X, y of TRAIN rooms only.
  testing        (eval/evaluate.py) + labels and visibility of TEST rooms, for scoring only.
  Ground truth = X (labelled voxel centres), y (1 occupied / 0 free), and per frame which voxels it sees.

  python utils/dataset.py          # prints the structure of one frame item and one room batch
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.arkit import ROT_K  # noqa: E402


# --------------------------------------------------------------------------- splits
def split_packs(packs: list[Path], train: str = "Training", test: str = "Validation"):
    """(train_packs, test_packs) by the pack's official split; asserts they share no physical space."""
    meta = {p: json.loads((p / "meta.json").read_text()) for p in packs}
    tr = [p for p in packs if meta[p]["split"] == train]
    te = [p for p in packs if meta[p]["split"] == test]
    shared = {meta[p]["space_group"] for p in tr} & {meta[p]["space_group"] for p in te}
    assert not shared, f"train and test share physical spaces: {shared}"
    return tr, te


def complete_packs(root: Path) -> list[Path]:
    return sorted(d for d in root.iterdir() if (d / ".complete").exists())


# --------------------------------------------------------------------------- frames
class FrameDataset(Dataset):
    """All pool frames of the given packs. Item = dict (see describe() output)."""

    def __init__(self, packs: list[Path], token_cache: str | None = "dinov2_vits14", images: bool = True,
                 labels: bool = True):
        self.packs, self.token_cache, self.images, self.labels = packs, token_cache, images, labels
        self._z, self._tok, self._meta = {}, {}, {}
        self.index = []                                       # (pack, pool index)
        for p in packs:
            self._meta[p] = json.loads((p / "meta.json").read_text())
            self._z[p] = dict(np.load(p / "pack.npz"))
            if token_cache:
                self._tok[p] = np.load(p / f"feats_{token_cache}.npy", mmap_mode="r")
            self.index += [(p, i) for i in range(len(self._z[p]["names"]))]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, n: int) -> dict:
        p, i = self.index[n]
        z, meta = self._z[p], self._meta[p]
        name = str(z["names"][i])
        item = {"image_id": f"{p.name}/{name}", "video_id": p.name, "pool_index": i,
                "space_group": meta["space_group"],
                "R": torch.from_numpy(z["R_c2w"][i].astype(np.float32)),
                "C": torch.from_numpy(z["C"][i].astype(np.float32)),
                "intr": torch.from_numpy(z["intr"][i].astype(np.float32))}
        if self.images:
            k = ROT_K.get(meta.get("sky_direction", "Up"), 0)
            img = np.rot90(np.asarray(Image.open(p / "rgb" / name).convert("RGB")), k).copy()
            item["image"] = torch.from_numpy(img).permute(2, 0, 1).float() / 255     # (3, H, W) upright
            item["rot_k"] = k
        if self.token_cache:
            item["tokens"] = torch.from_numpy(np.array(self._tok[p][i])).float()     # (D, Gh, Gw) sensor orient.
        if self.labels:
            ptr, idx = z["occ_vis_ptr"], z["occ_vis_idx"]
            item["gt_occ_seen"] = torch.from_numpy(idx[ptr[i]:ptr[i + 1]].astype(np.int64))
            ptr, idx = z["free_vis_ptr"], z["free_vis_idx"]
            item["gt_free_seen"] = torch.from_numpy(idx[ptr[i]:ptr[i + 1]].astype(np.int64))
        return item


def collate_frames(batch: list[dict]) -> dict:
    """Stack fixed-size fields; keep variable-length ones (voxel lists, ids) as lists."""
    out = {}
    for key in batch[0]:
        vals = [b[key] for b in batch]
        same = isinstance(vals[0], torch.Tensor) and all(v.shape == vals[0].shape for v in vals)
        out[key] = torch.stack(vals) if same and not key.startswith("gt_") else vals
    return out


# --------------------------------------------------------------------------- rooms
def few_and_all(P: int, rng: np.random.Generator, kmax_few: int = 10) -> dict[str, np.ndarray]:
    """Two view sets of a room: 'few' = k in [1, kmax_few] (log-uniform; half the time the greedy prefix,
    half a random subset), 'all' = all P pool frames."""
    k = int(round(np.exp(rng.uniform(0, np.log(kmax_few)))))
    few = np.arange(k) if rng.random() < 0.5 else np.sort(rng.choice(P, k, replace=False))
    return {"few": few, "all": np.arange(P)}


class RoomDataset(Dataset):
    """Rooms; each item samples view sets with `sampler`. Tokens are preloaded (optionally on the GPU).

    labels=False (training): ground truth is not even loaded, so the model cannot see it.
    """

    def __init__(self, packs: list[Path], token_cache: str = "dinov2_vits14", sampler=few_and_all,
                 device: str = "cpu", labels: bool = False, seed: int = 0, depth: bool = False,
                 teacher_emb: bool = False):
        """depth=True: also load per-patch depth histograms (utils/depth.py) as a TRAINING target."""
        self.packs, self.sampler, self.labels = packs, sampler, labels
        self.rng = np.random.default_rng(seed)
        self.rooms = []
        for p in packs:
            z = np.load(p / "pack.npz")
            meta = json.loads((p / "meta.json").read_text())
            t = lambda a: torch.from_numpy(np.asarray(a, dtype=np.float32)).to(device)
            r = {"video_id": p.name, "space_group": meta["space_group"],
                 "image_ids": np.array([f"{p.name}/{n}" for n in z["names"]]),
                 "tokens": np.load(p / f"feats_{token_cache}.npy", mmap_mode="r"),   # fp16, memory-mapped
                 "R": t(z["R_c2w"]), "C": t(z["C"]), "intr": t(z["intr"])}
            if depth:         # memory-mapped (fp16), read per item: keeps RAM / commit low on this PC
                from utils.depth import depth_hist
                f = p / "depth_hist32_14x18.npy"
                if not f.exists():
                    depth_hist(p)
                r["dhist"] = np.load(f, mmap_mode="r")
            if teacher_emb:   # sensor-depth teacher embeddings z* (eval/train_depth_teacher.py), training only
                r["temb"] = np.load(p / "depth_teacher64.npy", mmap_mode="r")                   # fp16, mmap
            if labels:
                r["X"] = t(np.concatenate([z["occ"], z["free"]]))
                r["y"] = t(np.r_[np.ones(len(z["occ"])), np.zeros(len(z["free"]))])
            self.rooms.append(r)

    def __len__(self):
        return len(self.rooms)

    def __getitem__(self, n: int) -> dict:
        r = self.rooms[n]
        sets = self.sampler(len(r["image_ids"]), self.rng)
        item = {"video_id": r["video_id"], "space_group": r["space_group"]}
        for name, S in sets.items():
            dev = r["R"].device
            St = torch.from_numpy(S).to(dev)
            tok = torch.from_numpy(np.ascontiguousarray(r["tokens"][np.sort(S)][np.argsort(np.argsort(S))])).to(dev)
            item[name] = {"idx": S, "image_ids": [str(x) for x in r["image_ids"][S]], "tokens": tok,
                          "R": r["R"][St], "C": r["C"][St], "intr": r["intr"][St]}
            for key in ("dhist", "temb"):
                if key in r:
                    a = r[key]
                    a = a[np.sort(S)][np.argsort(np.argsort(S))] if isinstance(a, np.ndarray) else a[St]
                    item[name][key] = torch.from_numpy(np.ascontiguousarray(a)).to(dev) if isinstance(a, np.ndarray) else a
        if self.labels:
            item["X"], item["y"] = r["X"], r["y"]
        return item


def pad_views(sets: list[dict]) -> dict:
    """List of B view sets (different k) -> batched tensors padded to K = max k, with mask (B, K)."""
    B, K = len(sets), max(len(s["idx"]) for s in sets)
    t0 = sets[0]["tokens"]
    dev = t0.device
    out = {"tokens": t0.new_zeros((B, K) + t0.shape[1:]),
           "R": torch.eye(3, device=dev).repeat(B, K, 1, 1),
           "C": torch.zeros(B, K, 3, device=dev),
           "intr": sets[0]["intr"][:1].repeat(B, K, 1),     # harmless filler for padded slots
           "mask": torch.zeros(B, K, dtype=torch.bool, device=dev),
           **({"dhist": sets[0]["dhist"].new_zeros((B, K) + sets[0]["dhist"].shape[1:])} if "dhist" in sets[0] else {}),
           **({"temb": sets[0]["temb"].new_zeros((B, K) + sets[0]["temb"].shape[1:])} if "temb" in sets[0] else {}),
           "idx": [s["idx"] for s in sets], "image_ids": [s["image_ids"] for s in sets]}
    for b, s in enumerate(sets):
        k = len(s["idx"])
        for key in ("tokens", "R", "C", "intr", "dhist", "temb"):
            if key in s:
                out[key][b, :k] = s[key]
        out["mask"][b, :k] = True
    return out


def collate_rooms(batch: list[dict]) -> dict:
    out = {"video_id": [b["video_id"] for b in batch], "space_group": [b["space_group"] for b in batch]}
    for key in batch[0]:
        if isinstance(batch[0][key], dict):
            out[key] = pad_views([b[key] for b in batch])
    if "X" in batch[0]:
        out["X"], out["y"] = [b["X"] for b in batch], [b["y"] for b in batch]   # variable voxel counts
    return out


# --------------------------------------------------------------------------- inspection
def describe(obj, name: str = "batch", indent: int = 0) -> None:
    """Print the structure of a batch/item: keys, shapes, dtypes, an example value."""
    pad = "  " * indent
    if isinstance(obj, dict):
        print(f"{pad}{name}: dict")
        for k, v in obj.items():
            describe(v, k, indent + 1)
    elif isinstance(obj, torch.Tensor):
        print(f"{pad}{name:14s} tensor {tuple(obj.shape)} {str(obj.dtype).replace('torch.', '')}")
    elif isinstance(obj, np.ndarray):
        print(f"{pad}{name:14s} array  {obj.shape} {obj.dtype}  e.g. {obj.ravel()[:3].tolist()}")
    elif isinstance(obj, list):
        first = obj[0] if obj else None
        if isinstance(first, (torch.Tensor, np.ndarray)):
            shapes = [tuple(x.shape) for x in obj[:3]]
            print(f"{pad}{name:14s} list of {len(obj)} tensors, shapes {shapes}{' ...' if len(obj) > 3 else ''}")
        elif isinstance(first, list):
            print(f"{pad}{name:14s} list of {len(obj)} lists, e.g. [{first[0]!r}, ...] (len {len(first)})")
        else:
            print(f"{pad}{name:14s} list of {len(obj)}, e.g. {first!r}")
    else:
        print(f"{pad}{name:14s} {type(obj).__name__} = {obj!r}")


def main() -> int:
    from torch.utils.data import DataLoader
    from utils.paths import PACKS

    train, test = split_packs(complete_packs(PACKS))
    print(f"packs: {len(train)} train rooms, {len(test)} test rooms (no shared physical space)\n")

    print("=== FrameDataset (one item = one image), loader batch of 4 frames ===")
    frames = FrameDataset(train[:2])
    print(f"len = {len(frames)} frames (2 rooms x 100 pool frames)")
    describe(next(iter(DataLoader(frames, batch_size=4, collate_fn=collate_frames))))

    print("\n=== RoomDataset (one item = one room, two view sets), loader batch of 4 rooms, labels=False ===")
    rooms = RoomDataset(train[:4])
    describe(next(iter(DataLoader(rooms, batch_size=4, shuffle=True, collate_fn=collate_rooms))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
