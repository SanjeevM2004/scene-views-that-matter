"""Training-only adaptive teacher prefixes and balanced seen/hidden voxel questions."""
from __future__ import annotations

import json

import numpy as np
import torch
from scipy.spatial import cKDTree

from utils.dataset import RoomDataset, collate_rooms


def first_observation(ptr, idx, n, P):
    first = np.full(n, P + 1, np.int32)
    for i in range(P):
        np.minimum.at(first, idx[ptr[i]:ptr[i + 1]], i + 1)
    return first


def prefix_plan(occ, first, k, radius, target_coverage=1.0):
    """Earliest prefix covering a requested fraction of nearby HIDDEN pool surface."""
    if radius < 0:
        raise ValueError("radius must be nonnegative")
    if not 0 < target_coverage <= 1:
        raise ValueError("target_coverage must be in (0, 1]")
    seen = first <= k
    if not seen.any():
        raise ValueError("student prefix has no observed surface")
    distance = cKDTree(occ[seen]).query(occ, k=1)[0]
    near = distance <= radius + 1e-7
    hidden_times = first[near & ~seen]
    if len(hidden_times):
        rank = int(np.ceil(target_coverage * len(hidden_times))) - 1
        t = max(k, int(np.partition(hidden_times, rank)[rank]))
    else:
        t = k
    union = first <= t
    return {"teacher_k": t, "near_hidden": int((near & ~seen).sum()),
            "union_hidden": int((union & ~seen).sum()), "distant_extra": int((union & ~near).sum())}


class HiddenTargetDataset(RoomDataset):
    def __init__(self, packs, token_cache, device="cpu", seed=0, kmax=10, radius=0.6,
                 points=1024, teacher_mode="adaptive", target_coverage=1.0, teacher_emb=False):
        if kmax < 1 or radius < 0 or points < 4:
            raise ValueError("kmax >= 1, radius >= 0 and points >= 4 required")
        if teacher_mode not in ("adaptive", "full"):
            raise ValueError("teacher_mode must be adaptive or full")
        if not 0 < target_coverage <= 1:
            raise ValueError("target_coverage must be in (0, 1]")
        # Check BEFORE RoomDataset can read/cache any depth targets.
        for p in packs:
            if json.loads((p / "meta.json").read_text())["split"] != "Training":
                raise ValueError("hidden targets may only load Training rooms")
        super().__init__(packs, token_cache, device=device, seed=seed, depth=True, teacher_emb=teacher_emb,
                         sampler=lambda P, rng: {"pool": np.arange(P)})
        self.kmax, self.radius, self.points, self.teacher_mode = kmax, radius, points, teacher_mode
        self.target_coverage = target_coverage
        self.targets, self.plans = [], {}
        for p in packs:
            with np.load(p / "pack.npz") as z:
                P = len(z["names"])
                occ, free = z["occ"], z["free"]
                fo = first_observation(z["occ_vis_ptr"], z["occ_vis_idx"], len(occ), P)
                ff = first_observation(z["free_vis_ptr"], z["free_vis_idx"], len(free), P)
                self.targets.append((occ, free, fo, ff))

    def __getitem__(self, n):
        # Read only the required teacher prefix, not all 100 token grids.
        r = self.rooms[n]
        P = len(r["image_ids"])
        k = round(np.exp(self.rng.uniform(0, np.log(min(self.kmax, P)))))
        occ, free, fo, ff = self.targets[n]
        if (n, k) not in self.plans:
            self.plans[n, k] = prefix_plan(occ, fo, k, self.radius, self.target_coverage)
        plan = dict(self.plans[n, k])
        t = plan["teacher_k"] if self.teacher_mode == "adaptive" else P
        plan.update(teacher_k=t, union_hidden=int(((fo <= t) & (fo > k)).sum()))
        if self.teacher_mode == "full":
            plan["distant_extra"] = int((fo <= t).sum() - (fo <= k).sum() - plan["near_hidden"])
        plan["student_k"] = k
        dev = r["R"].device
        tokens = torch.from_numpy(np.array(r["tokens"][:t])).to(dev)
        item = {"video_id": r["video_id"], "space_group": r["space_group"], "plan": plan}
        for name, K in (("few", k), ("all", t)):
            item[name] = {"idx": np.arange(K), "image_ids": r["image_ids"][:K].tolist(),
                          "tokens": tokens[:K],
                          **{key: r[key][:K] for key in ("R", "C", "intr", "dhist", "temb") if key in r}}
        pools = [np.flatnonzero(fo <= k), np.flatnonzero((fo > k) & (fo <= t)), np.flatnonzero(ff <= t)]
        if not len(pools[2]):
            raise ValueError("teacher union has no observed free voxels")
        # Half negatives, quarter seen positives, quarter hidden positives; redistribute if no hidden.
        ns = [self.points // 4, self.points // 4, self.points - 2 * (self.points // 4)]
        if not len(pools[1]):
            ns[0] += ns[1]
            ns[1] = 0
        X, y, hidden = [], [], []
        for group, (pool, count) in enumerate(zip(pools, ns)):
            ids = self.rng.choice(pool, count, replace=True) if count else np.zeros(0, int)
            X.append((free if group == 2 else occ)[ids])
            y.extend([float(group != 2)] * count)
            # Include teacher-only free voxels in the hidden group as well.
            hidden.extend((ff[ids] > k).tolist() if group == 2 else [group == 1] * count)
        item["questions"] = {"X": torch.tensor(np.concatenate(X), device=dev),
                             "y": torch.tensor(y, device=dev), "hidden": torch.tensor(hidden, device=dev)}
        return item

    def close(self):
        """Release token memory maps explicitly (important for Windows temporary packs)."""
        for room in self.rooms:
            room["tokens"]._mmap.close()


def collate_hidden_targets(batch):
    # The standard collator pads view dictionaries only.
    views = [{k: v for k, v in b.items() if k not in ("questions", "plan")} for b in batch]
    out = collate_rooms(views)
    out["questions"] = {key: torch.stack([b["questions"][key] for b in batch]) for key in batch[0]["questions"]}
    out["plans"] = [b["plan"] for b in batch]
    return out


# ---------------------------------------------------------------------------------------------------------
# Near-hidden questions for the BATCH models (eval/train_fuse.py): ask only what the k views make inferable.
def near_radius(occ: np.ndarray, frac: float = 0.1, lo: float = 0.6, hi: float = 1.5) -> float:
    """Room-size dependent radius: clip(frac * diagonal of the room's occupied bounding box, lo, hi) metres."""
    return float(np.clip(frac * np.linalg.norm(occ.max(0) - occ.min(0)), lo, hi))


def observed_by(ptr: np.ndarray, idx: np.ndarray, n: int, S) -> np.ndarray:
    """Voxels (of n) that any view in S observed (visibility lists include the occlusion test)."""
    m = np.zeros(n, bool)
    for i in S:
        m[idx[ptr[i]:ptr[i + 1]]] = True
    return m


def near_hidden_questions(occ, free, occ_vis, free_vis, S, radius, n_points, rng, pool_obs=None):
    """Balanced questions for the view set S (TRAINING rooms only):
      seen-occ   occupied voxels a view in S observed                         y = 1
      seen-free  free voxels a view in S observed                             y = 0
      hid-occ    occupied voxels the 100-view scan observed but no view in S, within `radius` of seen-occ   y = 1
      hid-free   free voxels likewise (so "near and unseen" never simply means occupied)                     y = 0
    Voxels farther than `radius` from everything S saw are never asked (they are not inferable from S).
    -> X (n, 3), y (n,), hidden (n,) bool, stats."""
    so = observed_by(*occ_vis, len(occ), S)
    sf = observed_by(*free_vis, len(free), S)
    if not so.any():                                   # nothing seen: only free-space questions are fair
        so_pts = occ[:0]
    else:
        so_pts = occ[so]
    if pool_obs is None:                               # observed by the 100-view scan
        pool_obs = (observed_by(*occ_vis, len(occ), range(len(occ_vis[0]) - 1)),
                    observed_by(*free_vis, len(free), range(len(free_vis[0]) - 1)))
    po, pf = pool_obs
    if len(so_pts):
        tree = cKDTree(so_pts)
        ho = np.flatnonzero(~so & po)
        ho = ho[tree.query(occ[ho], distance_upper_bound=radius)[0] <= radius] if len(ho) else ho
        hf = np.flatnonzero(~sf & pf)
        hf = hf[tree.query(free[hf], distance_upper_bound=radius)[0] <= radius] if len(hf) else hf
    else:
        ho = hf = np.zeros(0, int)
    pools = [(occ, np.flatnonzero(so), 1.0, False), (free, np.flatnonzero(sf), 0.0, False),
             (occ, ho, 1.0, True), (free, hf, 0.0, True)]
    live = [p for p in pools if len(p[1])]
    counts = np.full(len(live), n_points // len(live))
    counts[: n_points - counts.sum()] += 1
    X, y, hid, asked = [], [], [], {"occ": [], "free": []}
    for (pts, ids, lab, h), c in zip(live, counts):
        pick = rng.choice(ids, c, replace=len(ids) < c)
        X.append(pts[pick]); y.append(np.full(c, lab, np.float32)); hid.append(np.full(c, h))
        if h:
            asked["occ" if lab == 1.0 else "free"].append(pick)
    stats = {"seen_occ": int(so.sum()), "hid_occ": len(ho), "hid_free": len(hf), "radius": radius,
             "asked_occ": np.unique(np.concatenate(asked["occ"])) if asked["occ"] else np.zeros(0, int),
             "asked_free": np.unique(np.concatenate(asked["free"])) if asked["free"] else np.zeros(0, int)}
    return np.concatenate(X).astype(np.float32), np.concatenate(y), np.concatenate(hid), stats


def teacher_views(S, occ_vis, free_vis, asked_occ, asked_free, n_occ, n_free, max_extra=32, cover=0.95):
    """Teacher view set = the student's views + greedily the views observing most of the ASKED hidden voxels,
    until `cover` of them are observed or `max_extra` views are added. The teacher sees what the student
    lacks nearby, and nothing it is never asked about (no far-away rooms). Sparse: only (view, asked voxel)
    pairs are kept, so the greedy cover costs microseconds."""
    vs, us = [], []
    offset = 0
    for (ptr, idx), asked, n in ((occ_vis, asked_occ, n_occ), (free_vis, asked_free, n_free)):
        m = np.zeros(n, bool)
        m[asked] = True
        hit = m[idx]
        view = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))
        vs.append(view[hit])
        us.append(idx[hit].astype(np.int64) + offset)
        offset += n
    v, u = np.concatenate(vs), np.concatenate(us)
    chosen = list(S)
    if not len(v):
        return np.sort(np.array(chosen))
    P = len(occ_vis[0]) - 1
    total = len(np.unique(u))
    alive = np.ones(len(v), bool)
    taken = np.zeros(P, bool)
    taken[list(S)] = True
    covered = 0
    for _ in range(max_extra):
        gain = np.bincount(v[alive], minlength=P).astype(np.int64)
        gain[taken] = -1
        best = int(np.argmax(gain))
        if gain[best] <= 0:
            break
        taken[best] = True
        chosen.append(best)
        got = np.unique(u[alive & (v == best)])
        covered += len(got)
        alive &= ~np.isin(u, got)
        if covered >= cover * total:
            break
    return np.sort(np.array(chosen))


class NearHiddenDataset(RoomDataset):
    """RoomDataset (few = 1..kmax views, all = 100 views) + near-hidden occupancy questions per item."""

    def __init__(self, packs, token_cache, device="cpu", seed=0, kmax=20, points=1024, teacher_emb=True):
        for p in packs:                                # BEFORE any target is read
            if json.loads((p / "meta.json").read_text())["split"] != "Training":
                raise ValueError("near-hidden questions may only load Training rooms")
        from utils.dataset import few_and_all
        super().__init__(packs, token_cache, device=device, seed=seed, depth=True, teacher_emb=teacher_emb,
                         sampler=lambda P, rng: few_and_all(P, rng, kmax))
        self.points, self.geo, self.kmax = points, [], kmax
        for p in packs:
            with np.load(p / "pack.npz") as z:
                occ, free = z["occ"], z["free"]
                ov, fv = (z["occ_vis_ptr"], z["occ_vis_idx"]), (z["free_vis_ptr"], z["free_vis_idx"])
                pool = (observed_by(*ov, len(occ), range(len(ov[0]) - 1)),
                        observed_by(*fv, len(free), range(len(fv[0]) - 1)))
                self.geo.append((occ, free, ov, fv, near_radius(occ), pool))

    def __getitem__(self, n):
        from utils.dataset import few_and_all
        P = len(self.rooms[n]["image_ids"])
        few = few_and_all(P, self.rng, self.kmax)["few"]
        occ, free, ov, fv, rad, pool = self.geo[n]
        X, y, h, st = near_hidden_questions(occ, free, ov, fv, few, rad, self.points, self.rng, pool)
        T = teacher_views(few, ov, fv, st.pop("asked_occ"), st.pop("asked_free"), len(occ), len(free))
        st["teacher_k"] = len(T)
        sampler, self.sampler = self.sampler, (lambda P_, rng: {"few": few, "all": T})
        try:
            item = super().__getitem__(n)
        finally:
            self.sampler = sampler
        dev = self.rooms[n]["R"].device
        item["questions"] = {"X": torch.from_numpy(X).to(dev), "y": torch.from_numpy(y).to(dev),
                             "hidden": torch.from_numpy(h).to(dev)}
        item["qstats"] = st
        return item


def collate_near_hidden(batch):
    views = [{k: v for k, v in b.items() if k not in ("questions", "qstats")} for b in batch]
    out = collate_rooms(views)
    out["questions"] = {key: torch.stack([b["questions"][key] for b in batch]) for key in batch[0]["questions"]}
    out["qstats"] = [b["qstats"] for b in batch]
    return out
