"""Cached-feature store and view-set datasets.

Feature directory layout (written by scripts/extract_features.py or
scripts/make_synthetic.py):
  cls.npy       [N, V, 768] float16   DINOv2 CLS per view (V = 32 candidates)
  poses.npy     [N, V, 4, 4] float32  camera-to-world, OpenCV axes, +z up
  presence.npy  [N, C] uint8          object class present in scene
  counts.npy    [N, C] int32          object instance counts
  vis.npy       [N, V, C] bool        class visible in view (frustum test)
  meta.json     {"video_ids", "folds", "visit_ids", "classes", ...}
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class FeatureStore:
    def __init__(self, root: str):
        root = Path(root)
        self.root = root
        self.cls = np.load(root / "cls.npy", mmap_mode="r")
        self.poses = np.load(root / "poses.npy").astype(np.float32)
        self.presence = np.load(root / "presence.npy").astype(np.float32)
        self.vis = np.load(root / "vis.npy")
        self.meta = json.loads((root / "meta.json").read_text())
        self.classes = self.meta["classes"]
        n, v, _ = self.cls.shape
        self.n_scans, self.n_views = n, v
        assert self.poses.shape == (n, v, 4, 4), self.poses.shape
        assert self.presence.shape == (n, len(self.classes))
        assert self.vis.shape == (n, v, len(self.classes))

    def splits(self, val_frac: float = 0.1, seed: int = 0):
        """train/val from the 'Training' fold, grouped by visit_id (no venue leakage);
        test = the 'Validation' fold."""
        folds = np.array(self.meta["folds"])
        visits = np.array([str(x) for x in self.meta["visit_ids"]])
        train_pool = np.where(folds == "Training")[0]
        test = np.where(folds == "Validation")[0]
        uniq = np.unique(visits[train_pool])
        rng = np.random.default_rng(seed)
        rng.shuffle(uniq)
        n_val = max(1, int(round(val_frac * len(uniq))))
        val_visits = set(uniq[:n_val].tolist())
        is_val = np.array([visits[i] in val_visits for i in train_pool])
        return {"train": train_pool[~is_val], "val": train_pool[is_val], "test": test}


class ViewSetDataset(Dataset):
    """Each item: n_views views of one scan (random order).

    fixed=False: fresh random subset every access (training).
    fixed=True : `reps` deterministic subsets per scan (evaluation).
    The caller splits the first K views as context, the rest as targets.
    """

    def __init__(self, store: FeatureStore, scan_idx, n_views: int, fixed=False,
                 reps: int = 1, seed: int = 0):
        assert n_views <= store.n_views
        self.store, self.scan_idx, self.n_views = store, np.asarray(scan_idx), n_views
        self.fixed, self.reps = fixed, reps if fixed else 1
        if fixed:
            rng = np.random.default_rng(seed)
            self.subsets = np.stack([
                rng.permutation(store.n_views)[:n_views]
                for _ in range(len(self.scan_idx) * self.reps)])

    def __len__(self):
        return len(self.scan_idx) * self.reps

    def __getitem__(self, i):
        if self.fixed:
            s, views = self.scan_idx[i // self.reps], self.subsets[i]
        else:
            s = self.scan_idx[i]
            views = np.random.permutation(self.store.n_views)[: self.n_views]
        st = self.store
        return {
            "feats": torch.from_numpy(np.asarray(st.cls[s, views], dtype=np.float32)),
            "poses": torch.from_numpy(st.poses[s, views]),
            "presence": torch.from_numpy(st.presence[s]),
            "vis": torch.from_numpy(st.vis[s, views].astype(np.bool_)),
            "scan": torch.tensor(int(s)),
        }


class DeviceViews:
    """All features of a split held on one device; batches are sampled there.

    The whole ARKitScenes store is ~250 MB in fp16, so keeping it on the GPU
    removes the DataLoader bottleneck (the CPU loader left an A100 at ~6% use,
    which risks the cluster's 20-minute idle shutdown).
    Batch dicts match ViewSetDataset items: feats [B,n,D] float32, poses
    [B,n,4,4], presence [B,C], vis [B,n,C] bool.
    """

    def __init__(self, store: FeatureStore, scan_idx, device):
        idx = np.asarray(scan_idx)
        self.device = torch.device(device)
        self.n_scans, self.n_views = len(idx), store.n_views
        self.cls = torch.from_numpy(np.asarray(store.cls[idx], dtype=np.float16)).to(self.device)
        self.poses = torch.from_numpy(store.poses[idx]).to(self.device)
        self.presence = torch.from_numpy(store.presence[idx]).to(self.device)
        self.vis = torch.from_numpy(store.vis[idx].astype(np.bool_)).to(self.device)

    def gather(self, rows: torch.Tensor, views: torch.Tensor) -> dict:
        r = rows[:, None]
        return {"feats": self.cls[r, views].float(), "poses": self.poses[r, views],
                "presence": self.presence[rows], "vis": self.vis[r, views]}

    def _random_views(self, b: int, n: int, gen=None) -> torch.Tensor:
        return torch.rand(b, self.n_views, device=self.device, generator=gen).argsort(1)[:, :n]

    def random_batch(self, batch_size: int, n_views: int, gen=None) -> dict:
        rows = torch.randint(self.n_scans, (batch_size,), device=self.device, generator=gen)
        return self.gather(rows, self._random_views(batch_size, n_views, gen))

    def epoch(self, batch_size: int, n_views: int, gen=None):
        """One pass over all scans in random order, fresh random views per scan."""
        order = torch.randperm(self.n_scans, device=self.device, generator=gen)
        for i in range(0, self.n_scans, batch_size):
            rows = order[i:i + batch_size]
            yield self.gather(rows, self._random_views(len(rows), n_views, gen))

    def fixed(self, n_views: int, reps: int, seed: int, batch_size: int = 512):
        """Deterministic evaluation subsets: `reps` subsets per scan, same for every model."""
        rng = np.random.default_rng(seed)
        views = np.stack([rng.permutation(self.n_views)[:n_views] for _ in range(self.n_scans * reps)])
        rows = np.repeat(np.arange(self.n_scans), reps)
        views_t = torch.from_numpy(views).to(self.device)
        rows_t = torch.from_numpy(rows).to(self.device)
        for i in range(0, len(rows), batch_size):
            yield self.gather(rows_t[i:i + batch_size], views_t[i:i + batch_size])


def worker_init(worker_id: int):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed + worker_id)
