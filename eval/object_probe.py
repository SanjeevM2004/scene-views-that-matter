"""Object recognition probe: does the representation still know WHAT each object is (and where), as k grows?

For every annotated object of a room (ARKitScenes box, 17 classes):
  voxels   its surface voxels (labelled surface inside the box + scanned surface no pool frame saw)
  read     the representation at each voxel with the fixed readout (eval/probe.readout) + position code
  pool     a shared per-voxel layer, then mean and max over the object's voxels  (permutation-invariant)
  classify an MLP -> probability of each of the 17 classes
  centroid occupancy-probability-weighted mean of the voxels in the object's region (box + 30 cm), using the
           model's own occupancy probe
Scores per room and k:  rec_acc  share of objects whose top-1 class is right
                        rec_cent median centroid error (m)
                        rec_ok   share of objects with the right class AND centroid within 0.3 m
Fitted like every probe: training rooms (fit / validation split by space, early stopping); test rooms only scored.
The object's location is given (its true voxels): this asks "is the object's identity still in the
representation?", separately from detection (eval/ladder.py Obj, O2-O4).
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from eval.ladder import CLASSES, truth
from eval.probe import PE_DIM, position_encoding, readout, sample_views

VOX_PER_OBJECT = 48
CENTROID_OK = 0.3


def room_object_list(room) -> list[dict]:
    """Cached: per object {cls (0..16), idx (indices into the truth points), zone (indices), centre (3,)}."""
    if getattr(room, "_objlist", None) is None:
        from utils.object_eval import PAD, ZONE, object_boxes
        t = truth(room)
        P, occ = t["P"], t["occ"]
        out = []
        for b in object_boxes(room.pack):
            if b["label"] not in CLASSES:
                continue
            c, R, half = np.array(b["centroid"]), np.array(b["R"]), np.array(b["half"])
            q = np.abs((P - c) @ R)
            idx = np.flatnonzero(occ & (q <= half + PAD).all(1))
            if len(idx) == 0:
                continue
            out.append({"cls": CLASSES.index(b["label"]), "idx": idx, "centre": c,
                        "zone": np.flatnonzero((q <= half + ZONE).all(1))})
        room._objlist = out
    return room._objlist


def _subsample(idx: np.ndarray, n: int, rng=None) -> np.ndarray:
    if len(idx) <= n:
        return idx
    if rng is None:                                   # deterministic for evaluation
        return idx[np.linspace(0, len(idx) - 1, n).astype(int)]
    return rng.choice(idx, n, replace=False)


class ObjectProbe(nn.Module):
    def __init__(self, feat_dim: int, width: int = 128, dropout: float = 0.2, n_cls: int = len(CLASSES)):
        super().__init__()
        self.voxel = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat_dim + PE_DIM, width), nn.ReLU(),
                                   nn.Linear(width, width))
        self.head = nn.Sequential(nn.Linear(2 * width, width), nn.ReLU(), nn.Dropout(dropout), nn.Linear(width, n_cls))

    def forward(self, feats: torch.Tensor, owner: torch.Tensor, n_obj: int) -> torch.Tensor:
        """feats (V, F) of all voxels, owner (V,) object index -> class logits (n_obj, n_cls)."""
        h = self.voxel(feats)
        W = h.shape[1]
        mean = torch.zeros(n_obj, W, device=h.device, dtype=h.dtype).index_add_(0, owner, h)
        mean = mean / torch.bincount(owner, minlength=n_obj).clamp(min=1)[:, None]
        mx = torch.full((n_obj, W), -1e4, device=h.device, dtype=h.dtype).scatter_reduce(
            0, owner[:, None].expand(-1, W), h, reduce="amax", include_self=True)
        return self.head(torch.cat([mean, mx], -1))


def object_inputs(rep, views, room, objs, rng=None, chunk: int = 4096):
    """Per-voxel probe inputs (V, F) and owning object index (V,) for the given objects."""
    t = truth(room)
    idx = [_subsample(o["idx"], VOX_PER_OBJECT, rng) for o in objs]
    owner = torch.from_numpy(np.concatenate([np.full(len(i), j) for j, i in enumerate(idx)])).long().to(room.device)
    X = torch.from_numpy(t["P"][np.concatenate(idx)]).to(room.device)
    feats = torch.cat([torch.cat([readout(rep, views, X[s:s + chunk]), position_encoding(X[s:s + chunk], views)], -1)
                       for s in range(0, len(X), chunk)])
    return feats, owner


def object_logits(probe, rep, views, room, objs, rng=None, chunk: int = 4096):
    """Class logits (n_obj, 17) for the given objects, reading the representation at their voxels."""
    feats, owner = object_inputs(rep, views, room, objs, rng, chunk)
    return probe(feats, owner, len(objs))


def fit_object_probe(model, rooms, feat_dim, steps: int = 2000, rooms_per_step: int = 4, lr: float = 1e-3,
                     seed: int = 0, val_rooms=None, eval_every: int = 250, ckpt=None) -> ObjectProbe:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = rooms[0].device
    probe = ObjectProbe(feat_dim).to(dev)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    vrng = np.random.default_rng(123)
    val = [(r, sample_views(r.P, vrng)) for r in (val_rooms or []) for _ in range(3) if room_object_list(r)]
    best, best_state, best_step, t0 = float("inf"), None, 0, time.time()
    val_cache = []
    pool = [r for r in rooms if room_object_list(r)]
    start = 1
    if ckpt is not None and os.path.exists(ckpt):          # resume an interrupted fit
        ck = torch.load(ckpt, map_location=dev, weights_only=False)
        probe.load_state_dict(ck["probe"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        best, best_state, best_step = ck["best"], ck["best_state"], ck["best_step"]
        rng.bit_generator.state = ck["rng"]
        start = ck["step"] + 1
        print(f"  [probe Oc] resumed at step {start}", flush=True)
    for step in range(start, steps + 1):
        loss = 0.0
        for _ in range(rooms_per_step):
            room = pool[rng.integers(len(pool))]
            objs = room_object_list(room)
            with torch.no_grad():
                views = room.views(sample_views(room.P, rng))
                rep = model(views)
            y = torch.tensor([o["cls"] for o in objs], device=dev)
            loss = loss + F.cross_entropy(object_logits(probe, rep, views, room, objs, rng), y)
        loss = loss / rooms_per_step
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if val and (step % eval_every == 0 or step == steps):
            probe.eval()
            with torch.no_grad():
                if not val_cache:                              # frozen model: inputs computed once
                    for room, S in val:
                        views = room.views(S)
                        objs = room_object_list(room)
                        feats, owner = object_inputs(model(views), views, room, objs)
                        val_cache.append((feats, owner, len(objs), torch.tensor([o["cls"] for o in objs], device=dev)))
                vl = [F.cross_entropy(probe(fe, ow, n), y).item() for fe, ow, n, y in val_cache]
            probe.train()
            v = float(np.mean(vl))
            if v < best:
                best, best_step = v, step
                best_state = {k: x.detach().clone() for k, x in probe.state_dict().items()}
            if step % 500 == 0 or step == steps:
                print(f"  [probe Oc] step {step}/{steps}  loss {loss.item():.4f}  val {v:.4f} (best {best:.4f} @ "
                      f"{best_step})  ({time.time() - t0:.0f}s)", flush=True)
        if ckpt is not None and step % 250 == 0 and step < steps:
            torch.save({"probe": probe.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "best": best, "best_state": best_state, "best_step": best_step,
                        "rng": rng.bit_generator.state, "step": step}, str(ckpt) + ".tmp")
            os.replace(str(ckpt) + ".tmp", ckpt)
    if best_state is not None:
        probe.load_state_dict(best_state)
        print(f"  [probe Oc] kept step {best_step}", flush=True)
    return probe.eval()


@torch.no_grad()
def object_scores_rec(probe, rep, views, room, occ_prob_all: np.ndarray, thr: float) -> dict:
    """rec_acc, rec_cent, rec_ok for one room and view set. occ_prob_all (N+M,) occupancy probabilities."""
    objs = room_object_list(room)
    if not objs:
        return {"rec_acc": np.nan, "rec_cent": np.nan, "rec_ok": np.nan}
    pred = object_logits(probe, rep, views, room, objs).argmax(-1).cpu().numpy()
    P = truth(room)["P"]
    correct, err = [], []
    for o, c in zip(objs, pred):
        z = o["zone"]
        w = occ_prob_all[z] * (occ_prob_all[z] > thr)
        e = float(np.linalg.norm((w[:, None] * P[z]).sum(0) / w.sum() - o["centre"])) if w.sum() > 0 else np.inf
        correct.append(c == o["cls"])
        err.append(e)
    correct, err = np.array(correct), np.array(err)
    fin = err[np.isfinite(err)]
    return {"rec_acc": float(correct.mean()), "rec_cent": float(np.median(fin)) if len(fin) else np.nan,
            "rec_ok": float((correct & (err < CENTROID_OK)).mean())}
