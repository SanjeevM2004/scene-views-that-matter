"""The fixed readout and occupancy probe: how every model's representation is evaluated.

Question asked of a representation built from k views:  "is 3D point x a surface?"  ->  P(occupied).
The model is frozen; only the small probe is fitted, on training rooms, then tested on held-out rooms.

Readout (fixed, identical for every model; the model never sees x):
  1. project x into each of the k views (camera pose + intrinsics)            utils/sampling.py
  2. read the model's map of that view at the pixel where x lands (bilinear)
  3. average over the views that see x; append how many views see x           -> (N, out_dim + 1)
  4. append where x is relative to the k cameras: height above the mean camera height and distance
     to the nearest camera (Fourier features)                                 -> (N, 22)
Probe: small MLP on the readout -> logit of P(occupied).
Fitting (same for every probe): train rooms are split into fit rooms and validation rooms (by physical
space, never the test rooms); the probe is trained on the fit rooms with dropout + weight decay and the
weights with the lowest validation loss are kept (early stopping). Without this, a probe on 384-d
features memorises the 80 training rooms (train IoU 0.52 vs. test 0.36 for DINOv2).
Each probe then gets its own decision threshold (P > threshold = occupied), chosen to maximise IoU on the
validation rooms, so IoU/F-score do not punish a calibrated probe for a fixed 0.5 cut.

The same probe without step 1-3 (position only) is the control: it shows how much is predictable
from camera layout alone, so any gap above it is what the representation adds.

The same probe on ORACLE features (oracle_features) is the oracle representation G(k): instead of model
maps, each point gets "in how many of the k views did true depth see x as a surface / as empty".
It is read, fitted and thresholded exactly like the models, so G(k) and R(k) differ only in what the
representation contains (perfect geometry vs. the model's maps), not in how they are evaluated.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.room import Room, Views
from utils.sampling import sample_maps

PE_DIM = 22
POINT_BUDGET = 4e7   # max k * points * channels per chunk (about 160 MB in float32)


def fourier(x: torch.Tensor, freqs=(0.5, 1, 2, 4, 8)) -> torch.Tensor:
    """(N,) metres -> (N, 11): x plus sin/cos at a few spatial frequencies."""
    a = x[:, None] * (torch.tensor(freqs, device=x.device) * math.pi)
    return torch.cat([x[:, None], a.sin(), a.cos()], -1)


def position_encoding(X: torch.Tensor, views: Views) -> torch.Tensor:
    """(N, 3) points -> (N, 22): invariant to where the room sits in world coordinates."""
    h = X[:, 2] - views.C[:, 2].mean()
    r = torch.cdist(X, views.C).min(1).values
    return torch.cat([fourier(h), fourier(r)], -1)


def oracle_features(room: Room, S) -> torch.Tensor:
    """(N, 2) per labelled voxel: [views that saw x as surface, views that saw x as empty], log-scaled.
    Uses true depth: an evaluator-side reference only, never available to a model."""
    cs, cf = room.observed_counts(S)
    n = np.r_[cs, np.zeros(len(cf))], np.r_[np.zeros(len(cs)), cf]
    f = np.stack(n, -1).astype(np.float32)
    return torch.from_numpy(np.log1p(f) / math.log(101)).to(room.device)


def readout(rep, views: Views, X: torch.Tensor) -> torch.Tensor:
    """Fixed readout at points X: mean of the view maps over the views that see x, + view count,
    + (if the model has one) its own answer at x from its scene memory: rep = {"maps", "query"}.
    A per-view map can only describe points inside some view's frame; the query lets a model say
    something about points no view covers (hidden objects). The model builds its memory from the views
    only; the query just reads it at x (like any 3D field / occupancy network)."""
    maps = rep["maps"] if isinstance(rep, dict) else rep
    if maps is None:                                           # streaming model: no per-view maps, only its state
        from utils.sampling import project_points
        g, z = project_points(views, X)
        n = ((z > 0.1) & (z < 8.0) & (g.abs() < 1).all(-1)).float().sum(0)[:, None]   # views whose frame holds x
        return torch.cat([rep["query"](X).float(), torch.log1p(n) / math.log(101)], -1)
    feat, valid, _ = sample_maps(maps, views, X)               # (k,N,C), (k,N)
    m = valid[..., None].float()
    n = m.sum(0)                                               # (N,1) views that see x
    mean = (feat * m).sum(0) / n.clamp(min=1)
    parts = [mean, torch.log1p(n) / math.log(101)]
    if isinstance(rep, dict) and rep.get("query") is not None:
        parts.append(rep["query"](X).float())
    return torch.cat(parts, -1)


class OccupancyProbe(nn.Module):
    def __init__(self, map_dim: int, width: int = 128, dropout: float = 0.2, n_out: int = 1):
        """map_dim = model.out_dim (+ model.query_dim if it has a query), or 0 for the position-only control."""
        super().__init__()
        self.map_dim = map_dim
        self.proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(map_dim + 1, width), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(width, width)) if map_dim > 0 else None
        in_dim = (width if map_dim > 0 else 0) + PE_DIM
        self.head = nn.Sequential(nn.Linear(in_dim, 2 * width), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(2 * width, width), nn.ReLU(), nn.Linear(width, n_out))
        self.n_out = n_out
        self.register_buffer("threshold", torch.tensor(0.5))   # set by fit_probe on validation rooms

    def forward(self, feats: torch.Tensor | None, pe: torch.Tensor) -> torch.Tensor:
        x = pe if self.proj is None else torch.cat([self.proj(feats), pe], -1)
        out = self.head(x)
        return out.squeeze(-1) if self.n_out == 1 else out


def probe_logits(probe: OccupancyProbe, maps: torch.Tensor | None, views: Views, X: torch.Tensor,
                 chunk: int = 4096, feats: torch.Tensor | None = None) -> torch.Tensor:
    """Logits for points X given the model's maps for these views (maps unused by the control).
    feats (N, map_dim + 1): precomputed point features (oracle) used instead of the readout."""
    chunk = max(256, min(chunk, int(POINT_BUDGET // max(views.k * max(probe.map_dim, 1), 1))))
    out = []
    for s in range(0, len(X), chunk):
        x = X[s:s + chunk]
        f = feats[s:s + chunk] if feats is not None else readout(maps, views, x) if probe.map_dim > 0 else None
        out.append(probe(f, position_encoding(x, views)))
    return torch.cat(out)


def sample_views(P: int, rng: np.random.Generator) -> np.ndarray:
    """k log-uniform in [1, P]; half the time the first k (greedy prefix), half a random subset."""
    k = int(round(math.exp(rng.uniform(0, math.log(P)))))
    return np.arange(k) if rng.random() < 0.5 else np.sort(rng.choice(P, k, replace=False))


def sem_labels(room) -> torch.Tensor:
    """(N,) class of each labelled voxel (0 = other surface, 1..17 = eval/ladder.CLASSES); meaningful for occ voxels."""
    if getattr(room, "_sem", None) is None:
        from eval.ladder import truth
        room._sem = torch.from_numpy(truth(room)["cls"][: len(room.X)]).long().to(room.device)
    return room._sem


def split_fit_val(rooms: list[Room], every: int = 5) -> tuple[list[Room], list[Room]]:
    """Train rooms -> (fit rooms, validation rooms): every `every`-th physical space goes to validation."""
    groups = sorted({r.meta["space_group"] for r in rooms})
    val_g = set(groups[::every])
    return [r for r in rooms if r.meta["space_group"] not in val_g], [r for r in rooms if r.meta["space_group"] in val_g]


def make_val_set(rooms: list[Room], seed: int = 123, sets_per_room: int = 4, queries: int = 4096, sem: bool = False):
    """Fixed validation questions: (room, views S, query indices) drawn once, reused at every check.
    sem=True: queries are occupied voxels only (the semantic probe answers "which class, given surface")."""
    rng = np.random.default_rng(seed)
    pool = (lambda r: len(r.occ)) if sem else (lambda r: len(r.y))
    return [(r, sample_views(r.P, rng), torch.from_numpy(rng.integers(0, pool(r), queries)).to(r.device))
            for r in rooms for _ in range(sets_per_room)]


_VAL_CACHE: dict = {}
VAL_CACHE_ON = True     # False: recompute the validation inputs at every check (same numbers, no GPU-resident cache)


@torch.no_grad()
def _val_inputs(model, val_set, map_dim, oracle, sem):
    """Probe inputs of the FIXED validation questions, computed once (the model is frozen, so they never change):
    a pure speed-up, identical numbers. Kept on the GPU in float32."""
    key = (id(val_set), map_dim, oracle, sem)
    if not VAL_CACHE_ON:
        return _val_items(model, val_set, map_dim, oracle, sem)
    if key not in _VAL_CACHE:
        _VAL_CACHE.clear()                                   # one validation set alive at a time
        _VAL_CACHE[key] = list(_val_items(model, val_set, map_dim, oracle, sem))
    return _VAL_CACHE[key]


@torch.no_grad()
def _val_items(model, val_set, map_dim, oracle, sem):
    if True:
        for room, S, q in val_set:
            views = room.views(S)
            X = room.X[q]
            if oracle:
                f = oracle_features(room, S)[q]
            elif map_dim > 0:
                rep = model(views)
                f = torch.cat([readout(rep, views, X[s:s + 4096]) for s in range(0, len(X), 4096)])
            else:
                f = None
            target = sem_labels(room)[q] if sem else room.y[q]
            yield f, position_encoding(X, views), target


def val_predictions(probe, model, val_set, map_dim, oracle):
    """Logits and labels of all validation questions (probe in eval mode)."""
    was = probe.training
    probe.eval()
    with torch.no_grad():
        out = [(probe(f, pe), t) for f, pe, t in _val_inputs(model, val_set, map_dim, oracle, probe.n_out > 1)]
    probe.train(was)
    return out


def val_loss(probe, model, val_set, map_dim, oracle) -> float:
    pred = val_predictions(probe, model, val_set, map_dim, oracle)
    if probe.n_out > 1:
        return float(np.mean([F.cross_entropy(z, y).item() for z, y in pred]))
    return float(np.mean([F.binary_cross_entropy_with_logits(z, y).item() for z, y in pred]))


def best_threshold(probe, model, val_set, map_dim, oracle) -> float:
    """Threshold in 0.05..0.95 maximising the mean IoU of occupied voxels over the validation questions."""
    pred = val_predictions(probe, model, val_set, map_dim, oracle)
    grid = torch.linspace(0.05, 0.95, 19, device=pred[0][0].device)
    iou = torch.zeros_like(grid)
    for z, y in pred:
        P = torch.sigmoid(z)[None] > grid[:, None]            # (19, Q)
        t = (y > 0.5)[None]
        iou += (P & t).sum(1) / (P | t).sum(1).clamp(min=1)
    return float(grid[iou.argmax()])


def fit_probe(model, rooms: list[Room], map_dim: int, steps: int = 4000, rooms_per_step: int = 4,
              queries: int = 2048, width: int = 128, lr: float = 1e-3, seed: int = 0, tag: str = "",
              oracle: bool = False, val_rooms: list[Room] | None = None, eval_every: int = 250,
              weight_decay: float = 1e-2, dropout: float = 0.2, n_out: int = 1, ckpt=None) -> OccupancyProbe:
    """Fit the probe on `rooms` (binary cross-entropy on random labelled voxels); model frozen.
    val_rooms: keep the weights with the lowest loss on these rooms (early stopping).
    oracle=True: fit on oracle_features instead of model maps (map_dim must be 1)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = rooms[0].device
    probe = OccupancyProbe(map_dim, width, dropout, n_out).to(device)
    sem = n_out > 1                                     # semantic probe: class of occupied voxels
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
    val_set = make_val_set(val_rooms, sem=sem) if val_rooms else None
    best, best_state, best_step = float("inf"), None, 0
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    t0, run, start = time.time(), None, 1
    if ckpt is not None and Path(ckpt).exists():          # resume a fit that was interrupted (ckpt every 500 steps)
        ck = torch.load(ckpt, map_location=device, weights_only=False)
        probe.load_state_dict(ck["probe"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        best, best_state, best_step, run = ck["best"], ck["best_state"], ck["best_step"], ck["run"]
        rng.bit_generator.state = ck["rng"]
        start = ck["step"] + 1
        print(f"  [probe {tag}] resumed at step {start}", flush=True)
    for step in range(start, steps + 1):
        loss = 0.0
        for _ in range(rooms_per_step):
            room = rooms[rng.integers(len(rooms))]
            q = torch.from_numpy(rng.integers(0, len(room.occ) if sem else len(room.y), queries)).to(device)
            with torch.no_grad():
                S = sample_views(room.P, rng)
                views = room.views(S)
                maps = model(views) if map_dim > 0 and not oracle else None
                feats = oracle_features(room, S)[q] if oracle else None
            logits = probe_logits(probe, maps, views, room.X[q], feats=feats)
            loss = loss + (F.cross_entropy(logits, sem_labels(room)[q]) if sem
                           else F.binary_cross_entropy_with_logits(logits, room.y[q]))
        loss = loss / rooms_per_step
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        run = loss.item() if run is None else 0.98 * run + 0.02 * loss.item()
        if val_set is not None and (step % eval_every == 0 or step == steps):
            v = val_loss(probe, model, val_set, map_dim, oracle)
            if v < best:
                best, best_step = v, step
                best_state = {k: t.detach().clone() for k, t in probe.state_dict().items()}
        if step % 500 == 0 or step == steps:
            extra = f"  val {v:.4f} (best {best:.4f} @ {best_step})" if val_set is not None else ""
            print(f"  [probe {tag}] step {step}/{steps}  loss {run:.4f}{extra}  ({time.time() - t0:.0f}s)", flush=True)
            if ckpt is not None and step < steps:
                tmp = Path(str(ckpt) + ".tmp")
                torch.save({"probe": probe.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "best": best, "best_state": best_state, "best_step": best_step, "run": run,
                            "rng": rng.bit_generator.state, "step": step}, tmp)
                os.replace(tmp, ckpt)
    if best_state is not None:
        probe.load_state_dict(best_state)
        if not sem:
            probe.threshold.fill_(best_threshold(probe, model, val_set, map_dim, oracle))
        print(f"  [probe {tag}] kept step {best_step}, decision threshold {probe.threshold.item():.2f}", flush=True)
    return probe.eval()
