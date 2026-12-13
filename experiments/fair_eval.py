"""Fair evaluation: random frames, held-out test frames that overlap the given ones, threshold-free scores.

Protocol (per room, per k in --ks, per seed):
  given frames S : k frames drawn uniformly at random from the room's 100-frame pool (NOT the greedy first-k)
  test frames    : up to --n_test random pool frames not in S, >= 2 s from every frame in S, and with >= 30% of the
                   surface they see already seen by S (so the hidden part is next to known context)
  scored voxels  : what the test frames see and S did not (surface = 1, observed empty space = 0)
  methods        : ours (dinov2_depth_fuse), VGGT-style trained on our rooms (dinov2_vggtmini, own probe),
                   position-only control, VGGT-1B zero-shot re-run on the same random frames (binary output)
Scores
  voxel AUC / F1 vs. threshold on the scored voxels
  per object (>= 10 hidden surface voxels in the test frames):
    box score   = mean probability on the object's hidden surface inside its box
    empty score = mean probability on scored empty voxels inside the box or within 30 cm of it
    local AUC   = does the object's hidden surface score above the empty space around it (threshold-free)
    found(t)    = box score >= t AND empty score < t, swept over t

  python experiments/fair_eval.py --phase vggt  --rooms test       # VGGT-1B on the random frames (cached)
  python experiments/fair_eval.py --phase eval  --rooms test       # all methods -> results/fair_eval/<rooms>.jsonl
  python experiments/fair_eval.py --phase plot                     # figures -> experiments/plots/main/
--rooms: test | new (packed rooms in neither split) | a:b slice of the list. Every phase is resumable.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

from utils.room import Room  # noqa: E402
from utils.scene_viz import far_frames, frame_sees, object_boxes_aligned  # noqa: E402
from utils.voxels import pack_keys  # noqa: E402

PACKS = ROOT / "data" / "processed" / "packs"
SPLIT = ROOT / "results" / "performance" / "dinov2_depth_fuse" / "split.json"
OUT = ROOT / "results" / "fair_eval"
VCACHE = ROOT / "results" / "sota" / "vggt_random"
PLOTS = Path(__file__).resolve().parent / "plots" / "main"
METHODS = ("vggt", "vggt_f", "cut3r_f", "point3r_f", "vggt_ft", "cut3r_ft", "point3r_ft", "trained",
           "mix_vggt", "mix_cut3r", "mix_point3r", "control", "ours")
# point-based methods (occupied-voxel caches, scored as 0/1 like VGGT-1B); *_f = paper-faithful retrains
POINT_CACHE = {"vggt": VCACHE, "vggt_f": ROOT / "results" / "sota" / "vggt_faithful_random",
               "cut3r_f": ROOT / "results" / "sota" / "cut3r_faithful_random",
               "point3r_f": ROOT / "results" / "sota" / "point3r_faithful_random",
               "vggt_ft": ROOT / "results" / "sota" / "vggt_faithful_random_truepose",
               "cut3r_ft": ROOT / "results" / "sota" / "cut3r_faithful_random_truepose",
               "point3r_ft": ROOT / "results" / "sota" / "point3r_faithful_random_truepose"}
TS = np.round(np.arange(0.1, 0.71, 0.05), 2)
SHELL = 0.30
MIN_OVERLAP = 0.30


def room_list(spec: str) -> list[str]:
    sp = json.loads(SPLIT.read_text())
    if spec.startswith("train"):
        vids = sp["train"]
    elif spec.startswith("new"):
        known = set(sp["train"]) | set(sp["test"])
        vids = sorted(p.name for p in PACKS.iterdir() if (p / "pack.npz").exists() and p.name not in known)
    else:
        vids = sp["test"]
    if ":" in spec:
        a, b = (int(v) if v else None for v in spec.split(":")[-2:])
        vids = vids[a:b]
    return vids


def group_name(spec: str) -> str:
    return spec.split(":")[0]


def given_frames(vid: str, n_pool: int, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng([int(vid), k, seed])
    return np.sort(rng.choice(n_pool, k, replace=False))


def test_frames(rm, S, seen_occ, vid, k, seed, n_test):
    cand = []
    for f in far_frames(rm, S, 2.0):
        fs = frame_sees(rm, f)
        if len(fs) and seen_occ[fs].mean() >= MIN_OVERLAP:
            cand.append(int(f))
    rng = np.random.default_rng([int(vid), k, seed, 99])
    return sorted(rng.choice(cand, min(n_test, len(cand)), replace=False).tolist()) if cand else []


def auc(y: np.ndarray, s: np.ndarray) -> float:
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ------------------------------------------------------------------ VGGT-1B on random frames
def load_vggt_lowmem():
    """VGGT-1B built directly on the GPU and filled one tensor at a time (the stock loader needs ~5 GB of free RAM).
    Same precision as eval/sota_vggt.load_vggt: aggregator bf16, heads fp32."""
    from safetensors import safe_open
    from vggt.models.vggt import VGGT
    snap = next((ROOT / "checkpoints" / "hf" / "hub" / "models--facebook--VGGT-1B" / "snapshots").iterdir())
    cfg = json.loads((snap / "config.json").read_text())
    with torch.device("cuda"):                       # weights never pass through RAM
        m = VGGT(**{k: v for k, v in cfg.items() if not k.startswith("_")})
    params = dict(m.named_parameters()) | dict(m.named_buffers())
    dt = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16, "I64": torch.int64}
    with open(snap / "model.safetensors", "rb") as fh:      # plain reads: no memory map, ~one tensor in RAM at a time
        n_head = int.from_bytes(fh.read(8), "little")
        head = json.loads(fh.read(n_head))
        base = 8 + n_head
        names = [n for n in head if n != "__metadata__"]
        for n in names:
            info = head[n]
            a, b = info["data_offsets"]
            fh.seek(base + a)
            buf = bytearray(fh.read(b - a))
            t = torch.frombuffer(buf, dtype=dt[info["dtype"]]).reshape(info["shape"])
            params[n].data.copy_(t.to("cuda"))
            del buf, t
    missing = set(params) - set(names)
    if missing:
        print("  warning: not in checkpoint:", sorted(missing)[:5], len(missing))
    m = m.cuda()
    for mod in m.modules():                          # plain tensor attributes (e.g. _resnet_mean) are not moved by .cuda()
        for k_, v_ in list(vars(mod).items()):
            if isinstance(v_, torch.Tensor) and not v_.is_cuda:
                setattr(mod, k_, v_.cuda())
    m.aggregator.to(torch.bfloat16)
    return m.eval()


def phase_vggt(vids, ks, seeds, width=518, conf_drop=0.2):
    os.environ.setdefault("HF_HOME", str(ROOT / "checkpoints" / "hf"))
    from eval.sota_vggt import inplane, sim3, vggt_points
    load_vggt = load_vggt_lowmem
    from utils.features import load_pool_images
    from utils.gpu import free_gpu, limit_gpu, safe_call
    limit_gpu()
    VCACHE.mkdir(parents=True, exist_ok=True)
    model, t0 = None, time.time()
    for vid in vids:
        cache = VCACHE / f"{vid}.npz"
        saved = dict(np.load(cache)) if cache.exists() else {}
        todo = [(k, s) for k in ks for s in seeds if f"k{k}_s{s}" not in saved]
        if not todo:
            continue
        pack = PACKS / vid
        pz = np.load(pack / "pack.npz")
        R, C, vox = pz["R_c2w"], pz["C"], float(pz["voxel"])
        imgs, rot = load_pool_images(pack)
        Rr = inplane(rot)
        for k, s in todo:
            S = given_frames(vid, len(imgs), k, s)
            if model is None:
                model = load_vggt()
            out = safe_call(vggt_points, model, imgs[S], width)
            if out is None:
                continue
            pts, conf, Rp, Cp = out
            Ra, sc, t = sim3(Rp, Cp, R[S] @ Rr.T, C[S])
            keep = conf >= np.quantile(conf, conf_drop)
            w = sc * pts[keep] @ Ra.T + t
            saved[f"k{k}_s{s}"] = np.unique(pack_keys(np.floor(w / vox).astype(np.int64)))
            np.savez_compressed(cache, **saved)
            del pts, conf, out
            free_gpu()
        del imgs
        gc.collect()
        print(f"  vggt {vid} done ({time.time() - t0:.0f}s)", flush=True)


# ------------------------------------------------------------------ all methods
@torch.no_grad()
def phase_eval(vids, ks, seeds, n_test, group):
    from what_we_can_do import load_models
    from utils.scene_viz import predict
    from utils.object_eval import room_objects
    OUT.mkdir(parents=True, exist_ok=True)
    out_f = OUT / f"{group}.jsonl"
    done = set()
    if out_f.exists():
        for line in out_f.read_text().splitlines():
            r = json.loads(line)
            done.add((r["vid"], r["k"], r["seed"]))
    models, probes = load_models()
    t0 = time.time()
    for vid in vids:
        todo = [(k, s) for k in ks for s in seeds if (vid, k, s) not in done]
        if not todo:
            continue
        vc = VCACHE / f"{vid}.npz"
        vsaved = dict(np.load(vc)) if vc.exists() else {}
        rm = Room(PACKS / vid, "cuda", models["ours"].token_cache)
        objs = room_objects(rm)
        boxes = object_boxes_aligned(rm)
        n_occ = len(rm.occ)
        vox = float(np.load(rm.pack / "pack.npz")["voxel"])
        keys_X = pack_keys(np.floor(rm.X.cpu().numpy() / vox).astype(np.int64))
        free_np = rm.free if isinstance(rm.free, np.ndarray) else np.asarray(rm.free)
        for k, s in todo:
            has_v = f"k{k}_s{s}" in vsaved
            meths = METHODS if has_v else tuple(m for m in METHODS if m != "vggt")
            S = given_frames(vid, len(rm.names), k, s)
            cs, cf = rm.observed_counts(S)
            seen, seen_free = cs > 0, cf > 0
            T = test_frames(rm, S, seen, vid, k, s, n_test)
            if not T:
                continue
            u_occ = np.unique(np.concatenate([frame_sees(rm, f, "occ") for f in T]))
            u_free = np.unique(np.concatenate([frame_sees(rm, f, "free") for f in T]))
            u_occ, u_free = u_occ[~seen[u_occ]], u_free[~seen_free[u_free]]
            if len(u_occ) < 20 or len(u_free) < 20:
                continue
            probs = {"ours": predict(rm, models["ours"], probes["R"], S),
                     "trained": predict(rm, models["trained"], probes["T"], S),
                     "control": predict(rm, None, probes["B"], S)}
            own_thr = {m: float(r["thr"]) for m, r in probs.items()}
            probs = {m: r["p"] for m, r in probs.items()}
            if has_v:
                probs["vggt"] = np.isin(keys_X, vsaved[f"k{k}_s{s}"]).astype(float)
                own_thr["vggt"] = 0.5
            meths = tuple(m for m in METHODS if m in probs)
            y = np.r_[np.ones(len(u_occ), bool), np.zeros(len(u_free), bool)]
            idx = np.r_[u_occ, n_occ + u_free]
            row = dict(vid=vid, k=int(k), seed=int(s), given=S.tolist(), test=T, n_surf=int(len(u_occ)),
                       n_empty=int(len(u_free)), voxel={}, objects=[])
            for m in meths:
                sc = probs[m][idx]
                f1 = []
                for t in list(TS) + [own_thr[m]]:
                    P = sc >= t
                    tp, fp, fn = (P & y).sum(), (P & ~y).sum(), (~P & y).sum()
                    f1.append(float(2 * tp / max(2 * tp + fp + fn, 1)))
                row["voxel"][m] = dict(auc=auc(y, sc), f1=f1[:-1], f1_own=f1[-1], thr_own=own_thr[m])
            Fu = free_np[u_free]
            for i, (o, b) in enumerate(zip(objs, boxes)):
                s_u = np.intersect1d(o["surf"], u_occ)
                if len(s_u) < 10:
                    continue
                c, R, h = np.array(b["centroid"]), np.array(b["R"]), np.array(b["half"])
                near = u_free[(np.abs((Fu - c) @ R) <= h + SHELL).all(1)]
                vis = float(seen[o["surf"]].sum() / (len(o["surf"]) + len(o["extra"])))
                rec = dict(i=i, label=o["label"], vis=vis, n_hidden=int(len(s_u)), n_near_empty=int(len(near)))
                for m in meths:
                    ps, pe = probs[m][s_u], probs[m][n_occ + near]
                    yy = np.r_[np.ones(len(ps), bool), np.zeros(len(pe), bool)]
                    rec[m] = dict(box=float(ps.mean()), empty=float(pe.mean()) if len(pe) else 0.0,
                                  auc=auc(yy, np.r_[ps, pe]) if len(pe) >= 5 else float("nan"))
                row["objects"].append(rec)
            with open(out_f, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            del probs
            gc.collect()
            torch.cuda.empty_cache()
        print(f"  eval {vid} done ({time.time() - t0:.0f}s)", flush=True)
        del rm
        gc.collect()
        torch.cuda.empty_cache()


# ------------------------------------------------------------------ add point-based methods to existing rows
def phase_points(group, which=("vggt_f", "cut3r_f", "point3r_f", "vggt_ft", "cut3r_ft", "point3r_ft")):
    """Score cached point methods on the SAME given/test frames already stored in <group>.jsonl (no re-run
    of the neural models); rows are rewritten with the new methods added."""
    from utils.object_eval import room_objects
    rows = load_rows(group)
    by_vid = {}
    for r in rows:
        by_vid.setdefault(r["vid"], []).append(r)
    t0 = time.time()
    for vid, rs in by_vid.items():
        caches = {m: dict(np.load(POINT_CACHE[m] / f"{vid}.npz")) for m in which
                  if (POINT_CACHE[m] / f"{vid}.npz").exists()}
        if not caches:
            continue
        rm = Room(PACKS / vid, "cpu")
        objs, boxes = room_objects(rm), object_boxes_aligned(rm)
        n_occ = len(rm.occ)
        vox = float(np.load(rm.pack / "pack.npz")["voxel"])
        keys_X = pack_keys(np.floor(rm.X.numpy() / vox).astype(np.int64))
        free_np = np.asarray(rm.free)
        for r in rs:
            S, T = np.array(r["given"]), r["test"]
            cs, cf = rm.observed_counts(S)
            seen, seen_free = cs > 0, cf > 0
            u_occ = np.unique(np.concatenate([frame_sees(rm, f, "occ") for f in T]))
            u_free = np.unique(np.concatenate([frame_sees(rm, f, "free") for f in T]))
            u_occ, u_free = u_occ[~seen[u_occ]], u_free[~seen_free[u_free]]
            y = np.r_[np.ones(len(u_occ), bool), np.zeros(len(u_free), bool)]
            idx = np.r_[u_occ, n_occ + u_free]
            key = f"k{r['k']}_s{r['seed']}"
            probs = {m: np.isin(keys_X, c[key]).astype(float) for m, c in caches.items() if key in c}
            for m, pr in probs.items():
                sc = pr[idx]
                f1 = []
                for t in list(TS) + [0.5]:
                    P = sc >= t
                    tp, fp, fn = (P & y).sum(), (P & ~y).sum(), (~P & y).sum()
                    f1.append(float(2 * tp / max(2 * tp + fp + fn, 1)))
                r["voxel"][m] = dict(auc=auc(y, sc), f1=f1[:-1], f1_own=f1[-1], thr_own=0.5)
            Fu = free_np[u_free]
            for rec in r["objects"]:
                o, b = objs[rec["i"]], boxes[rec["i"]]
                s_u = np.intersect1d(o["surf"], u_occ)
                c, R, h = np.array(b["centroid"]), np.array(b["R"]), np.array(b["half"])
                near = u_free[(np.abs((Fu - c) @ R) <= h + SHELL).all(1)]
                for m, pr in probs.items():
                    ps, pe = pr[s_u], pr[n_occ + near]
                    yy = np.r_[np.ones(len(ps), bool), np.zeros(len(pe), bool)]
                    rec[m] = dict(box=float(ps.mean()), empty=float(pe.mean()) if len(pe) else 0.0,
                                  auc=auc(yy, np.r_[ps, pe]) if len(pe) >= 5 else float("nan"))
        print(f"  points {vid} ({time.time() - t0:.0f}s)", flush=True)
    with open(OUT / f"{group}.jsonl", "w") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)


# ------------------------------------------------------------------ add probe-read neural models to existing rows
# method key -> registered model name; each is read by its own probe (results/performance/<name>/probe_R.pt)
NEURAL = {"mix_vggt": "dinov2_mix_vggt", "mix_cut3r": "dinov2_mix_cut3r", "mix_point3r": "dinov2_mix_point3r",
          **{a: a for a in ("abl_full", "abl_nohidden", "abl_nobyol", "abl_nodepth", "abl_noprior", "abl_nomix",
                            "abl_nokeep")}}


def phase_neural(group, which):
    """Score neural models (+ their probes) on the SAME given/test frames already stored in <group>.jsonl."""
    from eval.probe import OccupancyProbe
    from models import get_model
    from utils.object_eval import room_objects
    from utils.scene_viz import predict
    rows = load_rows(group)
    by_vid = {}
    for r in rows:
        by_vid.setdefault(r["vid"], []).append(r)
    t0 = time.time()
    for name in which:
        mname = NEURAL[name]
        if all(name in r["voxel"] for r in rows):
            continue
        model = get_model(mname).to("cuda").eval()
        probe = OccupancyProbe(model.out_dim + model.query_dim, 128).to("cuda")
        probe.load_state_dict(torch.load(ROOT / "results" / "performance" / mname / "probe_R.pt", map_location="cuda"))
        probe.eval()
        for vid, rs in by_vid.items():
            if all(name in r["voxel"] for r in rs):
                continue
            rm = Room(PACKS / vid, "cuda", model.token_cache)
            objs, boxes = room_objects(rm), object_boxes_aligned(rm)
            n_occ = len(rm.occ)
            free_np = np.asarray(rm.free)
            for r in rs:
                S, T = np.array(r["given"]), r["test"]
                with torch.no_grad():
                    res = predict(rm, model, probe, S)
                pr, thr = res["p"], float(res["thr"])
                seen, seen_free = res["seen"], res["seen_free"]
                u_occ = np.unique(np.concatenate([frame_sees(rm, f, "occ") for f in T]))
                u_free = np.unique(np.concatenate([frame_sees(rm, f, "free") for f in T]))
                u_occ, u_free = u_occ[~seen[u_occ]], u_free[~seen_free[u_free]]
                y = np.r_[np.ones(len(u_occ), bool), np.zeros(len(u_free), bool)]
                sc = pr[np.r_[u_occ, n_occ + u_free]]
                f1 = []
                for t in list(TS) + [thr]:
                    P = sc >= t
                    tp, fp, fn = (P & y).sum(), (P & ~y).sum(), (~P & y).sum()
                    f1.append(float(2 * tp / max(2 * tp + fp + fn, 1)))
                r["voxel"][name] = dict(auc=auc(y, sc), f1=f1[:-1], f1_own=f1[-1], thr_own=thr)
                Fu = free_np[u_free]
                for rec in r["objects"]:
                    o, b = objs[rec["i"]], boxes[rec["i"]]
                    s_u = np.intersect1d(o["surf"], u_occ)
                    c, R, h = np.array(b["centroid"]), np.array(b["R"]), np.array(b["half"])
                    near = u_free[(np.abs((Fu - c) @ R) <= h + SHELL).all(1)]
                    ps, pe = pr[s_u], pr[n_occ + near]
                    yy = np.r_[np.ones(len(ps), bool), np.zeros(len(pe), bool)]
                    rec[name] = dict(box=float(ps.mean()), empty=float(pe.mean()) if len(pe) else 0.0,
                                     auc=auc(yy, np.r_[ps, pe]) if len(pe) >= 5 else float("nan"))
                del res
            del rm
            gc.collect()
            torch.cuda.empty_cache()
            print(f"  {name} {vid} ({time.time() - t0:.0f}s)", flush=True)
            with open(OUT / f"{group}.jsonl", "w") as fh:          # checkpoint after every room (resumable)
                fh.writelines(json.dumps(r) + "\n" for r in rows)
        del model, probe
        gc.collect()
        torch.cuda.empty_cache()


# ------------------------------------------------------------------ figures
def load_rows(group):
    f = OUT / f"{group}.jsonl"
    return [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []


def per_room(rows, k, fn):
    """fn(row) -> list of values; returns {vid: mean over all values of that room at k}."""
    out = {}
    for r in rows:
        if r["k"] == k:
            out.setdefault(r["vid"], []).extend(v for v in fn(r) if not np.isnan(v))
    return {v: np.mean(x) for v, x in out.items() if x}


def boot_ci(d: dict, n=4000, seed=0):
    v = np.array(list(d.values()))
    rng = np.random.default_rng(seed)
    bs = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return float(v.mean()), *np.percentile(bs, [2.5, 97.5])


def paired(da: dict, db: dict, n=4000, seed=0):
    keys = sorted(set(da) & set(db))
    return boot_ci({k: da[k] - db[k] for k in keys}, n, seed), sum(da[k] > db[k] for k in keys), len(keys)


def phase_plot(groups, ks):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from what_we_can_do import COL, NAME
    plt.rcParams.update({"font.size": 15, "axes.titlesize": 17, "axes.labelsize": 15, "legend.fontsize": 13})
    PLOTS.mkdir(parents=True, exist_ok=True)
    summary = {}
    for g in groups:
        rows = load_rows(g)
        if not rows:
            continue
        # paired: keep only the frame sets every available method was scored on (faithful baselines: seeds 0-2)
        meths = [m for m in METHODS if any(m in r["voxel"] for r in rows)]
        rows = [r for r in rows if all(m in r["voxel"] for m in meths)]
        n_rooms = len({r["vid"] for r in rows})
        n_obj = sum(len(r["objects"]) for r in rows)
        # ---- figure A: found rate vs threshold (box-average rule) and voxel F1 vs threshold
        fig, ax = plt.subplots(2, len(ks), figsize=(8 * len(ks), 13), squeeze=False)
        for c, k in enumerate(ks):
            for m in meths:
                curves, f1s = [], []
                for j, t in enumerate(TS):
                    curves.append(per_room(rows, k, lambda r, m=m, t=t: [float(o[m]["box"] >= t and o[m]["empty"] < t)
                                                                           for o in r["objects"]]))
                    f1s.append(per_room(rows, k, lambda r, m=m, j=j: [r["voxel"][m]["f1"][j]]))
                for a, cv in ((ax[0, c], curves), (ax[1, c], f1s)):
                    st = np.array([boot_ci(d) for d in cv])
                    a.fill_between(TS, st[:, 1], st[:, 2], color=COL[m], alpha=0.15, lw=0)
                    a.plot(TS, st[:, 0], "o-", color=COL[m], lw=3, ms=6, label=NAME[m])
            ax[0, c].set_title(f"{k} random frames given")
            ax[0, c].set_ylabel("objects found\n(mean prob. in box >= t, around it < t)")
            ax[1, c].set_ylabel("F1 on hidden voxels")
            for a in ax[:, c]:
                a.set_xlabel("threshold t")
                a.set_ylim(0, 1)
                a.grid(alpha=0.3)
                a.spines[["top", "right"]].set_visible(False)
        ax[0, 0].legend(loc="upper right")
        fig.suptitle(f"Fair test ({g} rooms: {n_rooms} rooms, {len({r['seed'] for r in rows})} random frame sets per room, {n_obj} object views): "
                     "every threshold, 95% CI over rooms", fontsize=19, weight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(PLOTS / f"6_fair_thresholds_{g}.png", dpi=110)
        plt.close(fig)
        # ---- figure B: threshold-free scores with paired comparisons
        metrics = (("object local AUC\n(hidden surface vs. empty space around it)",
                    lambda m: (lambda r: [o[m]["auc"] for o in r["objects"]])),
                   ("voxel AUC on hidden voxels", lambda m: (lambda r: [r["voxel"][m]["auc"]])),
                   ("mean prob. in box minus around it", lambda m: (lambda r: [o[m]["box"] - o[m]["empty"]
                                                                              for o in r["objects"]])))
        fig, ax = plt.subplots(1, len(metrics), figsize=(9 * len(metrics), 8.5))
        summary[g] = {}
        for a, (title, fn) in zip(ax, metrics):
            x = np.arange(len(ks))
            for j, m in enumerate(meths):
                st = [boot_ci(per_room(rows, k, fn(m))) for k in ks]
                v = np.array(st)
                bw = 0.84 / len(meths)
                a.bar(x + (j - (len(meths) - 1) / 2) * bw, v[:, 0], bw * 0.95, color=COL[m], label=NAME[m],
                      yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], capsize=4)
            lines = []
            for k in ks:
                d_o = per_room(rows, k, fn("ours"))
                txt = []
                for r_, lab in [x for x in (("trained", "trained VGGT"), ("vggt", "VGGT-1B")) if x[0] in meths]:
                    (mn, lo, hi), wins, n = paired(d_o, per_room(rows, k, fn(r_)))
                    txt.append(f"{lab} {mn:+.3f} [{lo:+.3f},{hi:+.3f}] {wins}/{n}")
                    summary[g].setdefault(title.split("\n")[0], {}).setdefault(str(k), {})[r_] = \
                        dict(diff=mn, lo=lo, hi=hi, wins=wins, n=n)
                lines.append(f"k={k}: " + " | ".join(txt))
            a.set_xticks(x, [f"{k} frames" for k in ks])
            a.set_title(title)
            a.grid(axis="y", alpha=0.3)
            a.spines[["top", "right"]].set_visible(False)
            a.text(0.5, -0.13, "ours minus ... [95% CI] rooms ours wins\n" + "\n".join(lines), transform=a.transAxes,
                   ha="center", va="top", fontsize=11.5, family="monospace")
            if "AUC" in title:
                a.axhline(0.5, color="k", lw=1, ls=":")
                a.set_ylim(0.4, 1.0)
        h, l = ax[0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.95), frameon=False)
        fig.suptitle(f"Threshold-free scores ({g} rooms, random frames, test frames with >= 30% overlap)",
                     fontsize=19, weight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.86))
        fig.savefig(PLOTS / f"7_fair_threshold_free_{g}.png", dpi=110, bbox_inches="tight")
        plt.close(fig)
        print(f"[{g}] rooms {n_rooms}, sets {len(rows)}, object views {n_obj}")
        for title, d in summary[g].items():
            for k, v in d.items():
                print(f"  {title} k={k}: " + "  ".join(f"ours-{r} {x['diff']:+.3f} [{x['lo']:+.3f},{x['hi']:+.3f}] "
                                                       f"wins {x['wins']}/{x['n']}" for r, x in v.items()))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))


METRICS = (("object local AUC\n(its hidden surface vs. empty space around it)",
            lambda m: (lambda r: [o[m]["auc"] for o in r["objects"]])),
           ("voxel AUC on hidden space", lambda m: (lambda r: [r["voxel"][m]["auc"]])),
           ("F1 on hidden space\n(each method's own threshold)", lambda m: (lambda r: [r["voxel"][m]["f1_own"]])))
# figure sets: (file, title, methods, methods 'ours' is compared against, name overrides)
SETS = (("fair_vggt", "Fair test: VGGT trained with its paper recipe vs. ours",
         ("vggt_f", "vggt_ft", "ours"), ("vggt_f", "vggt_ft")),
        ("fair_cut3r", "Fair test: CUT3R trained with its paper recipe vs. ours",
         ("cut3r_f", "cut3r_ft", "ours"), ("cut3r_f", "cut3r_ft")),
        ("fair_point3r", "Fair test: Point3R trained with its paper recipe vs. ours",
         ("point3r_f", "point3r_ft", "ours"), ("point3r_f", "point3r_ft")),
        ("controlled", "Same pipeline, same losses, same data: only the cross-view mixer differs",
         ("mix_vggt", "mix_cut3r", "mix_point3r", "control", "ours"), ("mix_vggt", "mix_cut3r", "mix_point3r")))
SHORT = {"vggt_f": "VGGT (own poses)", "vggt_ft": "VGGT (true poses + scale)", "cut3r_f": "CUT3R (own poses)",
         "cut3r_ft": "CUT3R (true poses)", "point3r_f": "Point3R (own poses)", "point3r_ft": "Point3R (true poses)",
         "mix_vggt": "VGGT", "mix_cut3r": "CUT3R", "mix_point3r": "Point3R", "control": "control", "ours": "ours"}


def phase_sets(groups, ks):
    """One figure per comparison set: 3 threshold-free/own-threshold scores, 95% room-bootstrap CIs, paired diffs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from what_we_can_do import COL, NAME
    plt.rcParams.update({"font.size": 15, "axes.titlesize": 16, "legend.fontsize": 14})
    col = {**COL, "mix_vggt": "#00a6a6", "mix_cut3r": "#e58e00", "mix_point3r": "#6a994e"}
    name = {**NAME, "mix_vggt": "VGGT mixer (global attention) in our pipeline",
            "mix_cut3r": "CUT3R mixer (recurrent state) in our pipeline",
            "mix_point3r": "Point3R mixer (3D pointer memory) in our pipeline",
            "vggt_f": "VGGT, paper recipe (own predicted cameras)",
            "vggt_ft": "VGGT, paper recipe, placed with TRUE cameras + true scale (upper bound)",
            "cut3r_f": "CUT3R, paper recipe (own predicted cameras)",
            "cut3r_ft": "CUT3R, paper recipe, placed with TRUE cameras",
            "point3r_f": "Point3R, paper recipe (own predicted cameras)",
            "point3r_ft": "Point3R, paper recipe, placed with TRUE cameras"}
    table = {}
    for g in groups:
        all_rows = load_rows(g)
        for fname, title, meths, refs in SETS:
            rows = [r for r in all_rows if all(m in r["voxel"] for m in meths)]
            if not rows:
                continue
            n_rooms, n_sets = len({r["vid"] for r in rows}), len({r["seed"] for r in rows})
            fig, ax = plt.subplots(1, len(METRICS), figsize=(7.5 * len(METRICS), 7.8))
            for a, (mt, fn) in zip(ax, METRICS):
                x = np.arange(len(ks))
                bw = 0.82 / len(meths)
                for j, m in enumerate(meths):
                    v = np.array([boot_ci(per_room(rows, k, fn(m))) for k in ks])
                    a.bar(x + (j - (len(meths) - 1) / 2) * bw, v[:, 0], bw * 0.94, color=col[m], label=name[m],
                          yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], capsize=4)
                    for kk, k in enumerate(ks):
                        table.setdefault((g, fname), {}).setdefault(m, {}).setdefault(mt.split("\n")[0], {})[k] = v[kk, 0]
                lines = []
                for k in ks:
                    d_o = per_room(rows, k, fn("ours"))
                    txt = []
                    for r_ in refs:
                        (mn, lo, hi), wins, n = paired(d_o, per_room(rows, k, fn(r_)))
                        txt.append(f"{SHORT[r_]} {mn:+.3f} [{lo:+.3f},{hi:+.3f}] {wins}/{n}")
                    lines.append(f"k={k}: " + "\n      ".join(txt))
                a.set_xticks(x, [f"{k} frames" for k in ks])
                a.set_title(mt)
                a.grid(axis="y", alpha=0.3)
                a.spines[["top", "right"]].set_visible(False)
                a.text(0.5, -0.12, "ours minus ...  [95% CI]  rooms ours wins\n" + "\n".join(lines),
                       transform=a.transAxes, ha="center", va="top", fontsize=11, family="monospace")
                if "AUC" in mt:
                    a.axhline(0.5, color="k", lw=1, ls=":")
                    a.set_ylim(0.4, 0.85)
                    a.text(len(ks) - 0.55, 0.503, "chance", fontsize=11, ha="right", va="bottom")
                else:
                    a.set_ylim(0, 0.75)
            h, l = ax[0].get_legend_handles_labels()
            fig.legend(h, l, loc="upper center", ncol=min(len(meths), 3), bbox_to_anchor=(0.5, 0.905), frameon=False)
            fig.suptitle(f"{title}\n({g} rooms: {n_rooms} rooms x {n_sets} random frame sets; every method gets the "
                         "same k random frames)", fontsize=18, weight="bold")
            fig.tight_layout(rect=(0, 0, 1, 0.83 if len(meths) > 3 else 0.86))
            fig.savefig(PLOTS / f"10_{fname}_{g}.png", dpi=110, bbox_inches="tight")
            plt.close(fig)
    with open(OUT / "sets_table.txt", "w") as fh:
        for (g, fname), d in table.items():
            fh.write(f"[{g}] {fname}\n")
            for m, dd in d.items():
                fh.write(f"  {m:>12} " + "  ".join(f"{mt[:14]:>14}: " + " ".join(f"{v:.3f}" for v in x.values())
                                                for mt, x in dd.items()) + "\n")
    print((OUT / "sets_table.txt").read_text())


def found_at(r, m, t):
    return [float(o[m]["box"] >= t and o[m]["empty"] < t) for o in r["objects"]]


def phase_tune(ks, groups=("test", "new")):
    """Per method and k: the threshold that finds the most objects on TRAINING rooms (fair protocol), then the
    found rate at that threshold on the held-out groups, with room-bootstrap CIs and paired differences."""
    tr = load_rows("train")
    meths = [m for m in METHODS if all(m in r["voxel"] for r in tr)]
    tuned = {}
    for k in ks:
        tuned[k] = {}
        for m in meths:
            rates = [boot_ci(per_room(tr, k, lambda r, t=t: found_at(r, m, t)))[0] for t in TS]
            tuned[k][m] = float(TS[int(np.argmax(rates))])
    res = {"thresholds": {str(k): v for k, v in tuned.items()}}
    for g in groups:
        rows = load_rows(g)
        if not rows:
            continue
        res[g] = {}
        print(f"[{g}] found rate at the training-tuned threshold")
        for k in ks:
            d = {m: per_room(rows, k, lambda r, m=m: found_at(r, m, tuned[k][m])) for m in meths}
            line = {m: boot_ci(d[m]) for m in meths}
            res[g][str(k)] = {m: dict(t=tuned[k][m], rate=v[0], lo=v[1], hi=v[2]) for m, v in line.items()}
            txt = "  ".join(f"{m} {v[0]:.0%} [{v[1]:.0%},{v[2]:.0%}] (t={tuned[k][m]:.2f})" for m, v in line.items())
            pd = []
            for r_ in [x for x in ("trained", "control") if x in meths]:
                (mn, lo, hi), w, n = paired(d["ours"], d[r_])
                res[g][str(k)][f"ours-{r_}"] = dict(diff=mn, lo=lo, hi=hi, wins=w, n=n)
                pd.append(f"ours-{r_} {mn * 100:+.0f} [{lo * 100:+.0f},{hi * 100:+.0f}]")
            print(f"  k={k}: {txt}\n        " + "  ".join(pd))
    (OUT / "tuned.json").write_text(json.dumps(res, indent=1, default=float))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["vggt", "eval", "plot", "tune", "points", "neural", "sets"], required=True)
    ap.add_argument("--rooms", default="test")
    ap.add_argument("--ks", default="5,10,20")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n_test", type=int, default=10)
    ap.add_argument("--groups", default="test,new")
    ap.add_argument("--models", default="mix_vggt,mix_cut3r,mix_point3r", help="--phase neural: method keys of NEURAL")
    a = ap.parse_args()
    ks = [int(v) for v in a.ks.split(",")]
    seeds = [int(v) for v in a.seeds.split(",")]
    if a.phase == "tune":
        phase_tune(ks)
        return
    if a.phase == "plot":
        phase_plot(a.groups.split(","), ks)
        return
    if a.phase == "points":
        for g in a.groups.split(","):
            phase_points(g)
        return
    if a.phase == "sets":
        phase_sets(a.groups.split(","), ks)
        return
    if a.phase == "neural":
        for g in a.groups.split(","):
            phase_neural(g, a.models.split(","))
        return
    vids = room_list(a.rooms)
    print(f"{len(vids)} rooms")
    if a.phase == "vggt":
        phase_vggt(vids, ks, seeds)
    else:
        phase_eval(vids, ks, seeds, a.n_test, group_name(a.rooms))


if __name__ == "__main__":
    main()
