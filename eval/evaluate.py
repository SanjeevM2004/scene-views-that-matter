#!/usr/bin/env python3
"""Common evaluation pipeline: how good is a model's room representation after k = 0..100 views?

  1. load the room packs; train rooms = Training split, test rooms = Validation split (disjoint spaces)
  2. cache the model's frozen per-frame tokens if needed            (utils/features.py)
  3. fit the occupancy probe on train rooms, model frozen          (eval/probe.py)
     readout is fixed: project each 3D point into the views, read the model's maps there, average
     + the same probe on position only (control) and on oracle features (oracle representation)
  4. on every test room, for k = 0..K with views = the first k pool frames (greedy order):
        R(k)  model + probe          : P(occupied) for every labelled voxel
        B(k)  position-only probe    : control (what camera layout alone predicts)
        O(k)  geometry (counting)    : occupied exactly where the k views saw a surface (no probe);
                                       defines the geometric k*
  5. save per-room metrics, a summary and the plot to results/performance/<run>/

Metrics (all on labelled voxels: occupied = 1, free = 0; never-observed voxels are not scored):
  iou     IoU of predicted (P > t) vs. true occupied voxels; t = each probe's own threshold, chosen on
          validation rooms (from train) to maximise IoU             (O: = voxel coverage)
  fscore  F-score of predicted vs. true occupied voxel centres, 0.2 m tolerance
  ap      average precision of occupied voxels: threshold-free, so a calibrated probe is not punished
          for the 0.5 cut (hard 0/1 predictors get AP = recall + (1 - recall) * base rate)
  info    1 - CE_k / CE_0: share of label uncertainty removed (CE_0 = constant base-rate guess)
  unseen  IoU on voxels the k views did NOT observe            (O = 0 by definition -> amortization)
  + plot panel "saturation": each curve's IoU divided by its own value at k = 100, so curves with
    different ceilings can be compared on how fast they saturate (relative k*)
Object metrics (ARKitScenes 3D object boxes, utils/object_eval.py; same rule for every predictor):
  obj_found    share of the room's objects found: >= 50% of the object's surface predicted occupied AND
               >= 50% of what is predicted occupied within 30 cm of the box is real surface (guard)
  obj_visible  ... among objects >= 50% seen by the k views;  obj_hidden ... among the others
               (oracle counting can never find a hidden object; a representation can, by inference)
  obj_auc      threshold-free: how well the object's surface is ranked above the air right around it
  + summary "gap closed" per metric:  (R - B) / (G - B)  = share of the oracle's advantage over the
    position-only control that the representation recovers (0 = camera layout only, 1 = perfect geometry)
k = 0 is scored 0 for everything (no views, no representation), matching "0 views = 0%".

  python eval/evaluate.py --model dinov2
  python eval/evaluate.py --model dinov2 --reuse_probe          # skip probe fitting, re-evaluate + re-plot
  python eval/evaluate.py --model dinov2 --eval_rooms train --ks 1,2,3,5,10,20,50,100
         # in-sample check: score the TRAINING rooms (probe reused), suffix "_train" on all outputs
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, so `models`/`utils` imports work
from eval.ladder import LEVELS, N_SEM, ladder_scores, oracle_inputs  # noqa: E402
from eval.probe import fit_probe, OccupancyProbe, probe_logits, split_fit_val  # noqa: E402
from eval.object_probe import ObjectProbe, fit_object_probe, object_scores_rec  # noqa: E402
from utils.gpu import free_gpu, limit_gpu  # noqa: E402
from models import get_model  # noqa: E402
from utils.features import ensure_tokens  # noqa: E402
from utils.metrics import average_precision, bits, fscore  # noqa: E402
from utils.object_eval import object_scores, room_objects  # noqa: E402
from utils.paths import PACKS, RESULTS  # noqa: E402
from utils.plotting import smooth  # noqa: E402
from utils.room import Room  # noqa: E402

OUT = RESULTS / "performance"
METRICS = [("iou", "IoU with the room (occupied voxels, tuned threshold)"),
           ("fscore", "F-score of occupied voxels (0.2 m)"),
           ("ap", "Average precision (threshold-free)"),
           ("info", "Information: 1 - CE$_k$ / CE$_0$"),
           ("unseen", "IoU on voxels the k views did not see"),
           ("obj_found", "Objects found (visible + hidden, guarded)"),
           ("obj_visible", "Visible objects found (>= 50% seen)"),
           ("obj_hidden", "Hidden objects found (< 50% seen)"),
           ("obj_auc", "Object AUC: its surface vs. the air around it")]
PANELS = ["iou", "fscore", "ap", "info", "unseen", "saturation", "obj_found", "obj_hidden", "obj_auc"]
# key: (legend label, colour, line style, exact = no smoothing)
SERIES = {"O": ("Geometry: what the k views see, O(k)", "#3d3d3a", "-", True),
          "R": ("{model} + probe R(k)", "#2a78d6", "-", False),
          "B": ("Position-only probe (control)", "#eb6834", "--", False)}


# --------------------------------------------------------------------------- scoring
def counting_scores(name: str, seen_occ, observed, room: Room, y, ce0, tau, vis_occ) -> dict:
    """Oracle counting: occupied exactly where seen as a surface; labels known wherever observed."""
    pred = np.r_[seen_occ, np.zeros(len(room.free), bool)]
    objs = room_objects(room)
    no = np.zeros(len(room._extra_X), bool)       # geometry never sees the surface no pool frame saw
    obj = object_scores(pred, pred.astype(float), objs, len(room.occ), vis_occ, no, no.astype(float))
    if name == "O":
        o_occ, o_sem = oracle_inputs(room, seen_occ)
        obj |= {f"lad_{lv}": v for lv, v in ladder_scores(room, o_occ, o_sem, obj).items()}
    return {f"{name}_iou": seen_occ.mean(), f"{name}_fscore": fscore(room.occ[seen_occ], room.occ, tau),
            f"{name}_ap": average_precision(pred.astype(float), y),
            f"{name}_info": 1 - (ce0 * ~observed).mean() / ce0.mean(), f"{name}_unseen": 0.0,
            **{f"{name}_{m}": v for m, v in obj.items()}}


@torch.no_grad()
def score_room(model, probes: dict, room: Room, ks: list[int], prior: float, tau: float) -> list[dict]:
    y = room.y.cpu().numpy()
    occ = y == 1
    ce0 = bits(np.full_like(y, prior), y)
    X = room.X.cpu().numpy()
    names = ["O"] + [s for s in probes if s not in ("S", "Oc")]
    rows = [dict(video_id=room.vid, k=0, **{f"{s}_{m}": 0.0 for s in names for m, _ in METRICS},
                 **{f"{s}_lad_{lv}": 0.0 for s in names for lv in LEVELS},
                 **({"R_rec_acc": 0.0, "R_rec_ok": 0.0, "R_rec_cent": np.nan} if "Oc" in probes else {}))]
    for k in [k for k in ks if 1 <= k <= room.P]:
        S = np.arange(k)
        views = room.views(S)
        maps = model(views)                       # (k, out_dim, Gh, Gw)
        cs, cf = room.observed_counts(S)
        observed = np.r_[cs > 0, cf > 0]
        un = ~observed
        row = {"video_id": room.vid, "k": k}
        row |= counting_scores("O", cs > 0, observed, room, y, ce0, tau, cs > 0)
        Xall = torch.cat([room.X, room._extra_X]) if len(room._extra_X) else room.X
        sem = probe_logits(probes["S"], maps, views, Xall).argmax(-1).cpu().numpy() if "S" in probes else None
        for s, probe in probes.items():
            if s in ("S", "Oc"):
                continue
            p = torch.sigmoid(probe_logits(probe, maps, views, room.X)).cpu().numpy()
            P = p > probe.threshold.item()                # chosen on validation rooms
            row[f"{s}_iou"] = (P & occ).sum() / max((P | occ).sum(), 1)
            row[f"{s}_fscore"] = fscore(X[P], room.occ, tau)
            row[f"{s}_ap"] = average_precision(p, y)
            row[f"{s}_info"] = 1 - bits(p, y).mean() / ce0.mean()
            u = (P | occ) & un
            row[f"{s}_unseen"] = (P & occ & un).sum() / u.sum() if u.any() else np.nan
            objs = room_objects(room)
            pe = torch.sigmoid(probe_logits(probe, maps, views, room._extra_X)).cpu().numpy() \
                if len(room._extra_X) else np.zeros(0)
            obj = object_scores(P, p, objs, len(room.occ), cs > 0, pe > probe.threshold.item(), pe)
            for m, v in obj.items():
                row[f"{s}_{m}"] = v
            occ_all = np.r_[P, pe > probe.threshold.item()]
            for lv, v in ladder_scores(room, occ_all, sem if s == "R" else None, obj).items():
                row[f"{s}_lad_{lv}"] = v
            if s == "R" and "Oc" in probes:              # object recognition: class + centroid
                for m, v in object_scores_rec(probes["Oc"], maps, views, room, np.r_[p, pe],
                                              probe.threshold.item()).items():
                    row[f"R_{m}"] = v
        rows.append(row)
    return rows


def curves(rows: list[dict], key: str):
    """Mean and standard error over test rooms, per k (nan where no room has a value)."""
    ks = sorted({r["k"] for r in rows})
    mean, se = [], []
    for k in ks:
        v = np.array([r[key] for r in rows if r["k"] == k], dtype=float)
        ok = ~np.isnan(v)
        mean.append(v[ok].mean() if ok.any() else np.nan)
        se.append(v[ok].std() / np.sqrt(ok.sum()) if ok.any() else np.nan)
    return np.array(ks), np.array(mean), np.array(se)


def sparse_mask(rows: list[dict], key: str, min_rooms: int = 10) -> np.ndarray:
    """True for k where fewer than min_rooms rooms have a value (e.g. hardly any hidden objects left)."""
    ks = sorted({r["k"] for r in rows})
    return np.array([sum(1 for r in rows if r["k"] == k and not np.isnan(r[key])) < min_rooms for k in ks])


def k_first(ks, y, thr):
    hit = ks[y >= thr]
    return int(hit[0]) if len(hit) else None


def saturation(rows: list[dict], s: str, window: int):
    """IoU curve of series s divided by its own (smoothed) value at the largest k."""
    ks, mean, _ = curves(rows, f"{s}_iou")
    c = mean if SERIES[s][3] else smooth(mean, window)
    return ks, (c / c[-1] if c[-1] > 0 else c * np.nan)


# --------------------------------------------------------------------------- plot
def plot(rows: list[dict], model_label: str, n_test: int, window: int, path: Path, which: str = "held-out"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#8a8984", "axes.labelcolor": "#3d3d3a",
                         "xtick.color": "#52514e", "ytick.color": "#52514e"})
    series = [s for s in SERIES if f"{s}_iou" in rows[0]]
    fig, axes = plt.subplots(3, 3, figsize=(19, 15))
    titles = dict(METRICS)
    for ax, m in zip(axes.flat, PANELS):
        if m == "saturation":
            continue
        title = titles[m]
        for s in series:
            label, col, ls, exact = SERIES[s]
            label = label.format(model=model_label)
            ks, mean, se = curves(rows, f"{s}_{m}")
            if m == "obj_hidden":                   # too few hidden objects left to average
                bad = sparse_mask(rows, f"{s}_{m}")
                mean, se = np.where(bad, np.nan, mean), np.where(bad, np.nan, se)
            if exact:
                ax.plot(ks, mean, color=col, lw=1.8, ls=ls, label=label)
                continue
            ax.plot(ks, mean, color=col, lw=0.8, alpha=0.3)
            ax.fill_between(ks, smooth(mean - se, window), smooth(mean + se, window), color=col, alpha=0.12, lw=0)
            ax.plot(ks, smooth(mean, window), color=col, lw=2, ls=ls, label=label)
        ax.set_title(title, fontsize=12, loc="left", color="#0b0b0b")
    ax = axes.flat[PANELS.index("saturation")]
    short = {"O": "Geometry (counting)",
             "R": model_label, "B": "Position-only control"}
    for s in [s for s in series if s != "B"]:      # the control has no meaningful ceiling
        label, col, ls, exact = SERIES[s]
        ks, rel = saturation(rows, s, window)
        ax.plot(ks, rel, color=col, lw=1.8 if exact else 2, ls=ls,
                label=f"{short[s]}: k* = {k_first(ks, rel, 0.95)}")
    ax.axhline(0.95, color="#8a8984", lw=1, ls=":")
    ax.set_title("Saturation: IoU / its own value at k = 100", fontsize=12, loc="left", color="#0b0b0b")
    ax.legend(loc="lower right", frameon=False, fontsize=9, title="k* = first k reaching 95%", title_fontsize=9)
    for ax in axes.flat:
        ax.set_xlim(0, max(r["k"] for r in rows))
        ax.set_ylim(-0.02, 1.05)
        ax.set_xlabel("views k (first k frames of the greedy pool)")
        ax.grid(axis="y", color="#e4e3dc", lw=0.8)
    h, lab = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper left", bbox_to_anchor=(0.04, 0.967), ncol=5, frameon=False, fontsize=10)
    fig.suptitle(f"How many views? {model_label}, mean over {n_test} {which} ARKitScenes rooms",
                 fontsize=14, x=0.04, ha="left", color="#0b0b0b")
    fig.text(0.04, 0.01, f"Probe curves (G, R, control): thin = raw mean per k, bold = moving average over {window} "
             "k-values, band = +/-1 SE over rooms; all use the same probe recipe (early stopping, threshold tuned on validation rooms). "
             "Geometry curve O(k) is exact. Hidden objects: shown while >= 10 rooms still have some.", fontsize=9, color="#52514e")
    fig.tight_layout(rect=(0, 0.02, 1, 0.94))
    fig.savefig(path, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="dinov2", help="name registered in models/__init__.py")
    p.add_argument("--variant", default=None, help="model variant (e.g. vitb14 for dinov2)")
    p.add_argument("--run", default=None, help="results subfolder name (default: model name [+ variant])")
    p.add_argument("--packs", type=Path, default=PACKS)
    p.add_argument("--train_split", default="Training")
    p.add_argument("--test_split", default="Validation")
    p.add_argument("--kmax", type=int, default=100)
    p.add_argument("--steps", type=int, default=4000, help="probe fitting steps")
    p.add_argument("--rooms_per_step", type=int, default=4)
    p.add_argument("--queries", type=int, default=2048)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--tau", type=float, default=0.2, help="F-score tolerance (m)")
    p.add_argument("--smooth", type=int, default=7, help="moving-average window over k for the plot")
    p.add_argument("--no_control", action="store_true", help="skip the position-only control probe")
    p.add_argument("--reuse_probe", action="store_true", help="load fitted probes from the run folder")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpt", default=None, help="model weights (trained models; default: their own default)")
    p.add_argument("--eval_rooms", choices=("test", "train"), default="test",
                   help="test = held-out rooms (default); train = the probe's/model's own training rooms")
    p.add_argument("--ks", default=None, help="comma-separated k values to score (default: 1..kmax)")
    p.add_argument("--resume", action="store_true", help="skip test rooms already scored (per-room cache)")
    p.add_argument("--rooms", default=None, help="score only this slice of the rooms, e.g. 0:5, and stop after "
                   "caching them (short foreground runs); a final run without --rooms assembles everything")
    args = p.parse_args()

    warnings.filterwarnings("ignore")
    limit_gpu(0.85)                                   # leave VRAM headroom: long unattended runs must not crash
    device = "cuda" if torch.cuda.is_available() else "cpu"
    kw = ({"variant": args.variant} if args.variant else {}) | ({"ckpt": args.ckpt} if args.ckpt else {})
    model = get_model(args.model, **kw).to(device).eval()
    sfx = "_train" if args.eval_rooms == "train" else ""
    ks = [int(k) for k in args.ks.split(",")] if args.ks else list(range(1, args.kmax + 1))
    run = args.run or (model.name + (f"_{args.variant}" if args.variant else ""))
    out = OUT / run
    out.mkdir(parents=True, exist_ok=True)

    # 1-2. rooms + cached tokens
    packs = sorted(d for d in args.packs.iterdir() if (d / ".complete").exists())
    ensure_tokens(model, packs, device)
    rooms = [Room(d, device, model.token_cache) for d in packs]
    train = [r for r in rooms if r.meta["split"] == args.train_split]
    test = [r for r in rooms if r.meta["split"] == args.test_split]
    shared = {r.meta["space_group"] for r in train} & {r.meta["space_group"] for r in test}
    assert not shared, f"train and test share physical spaces: {shared}"
    prior = float(np.mean(np.concatenate([r.y.cpu().numpy() for r in train])))
    print(f"model {run}: {len(train)} train rooms, {len(test)} test rooms, occupied base rate {prior:.3f}, "
          f"maps {model.out_dim}-d", flush=True)

    # 3. probes: fitted on the fit rooms, early-stopped on validation rooms (both from the TRAIN split)
    fit_rooms, val_rooms = split_fit_val(train)
    print(f"probe rooms: {len(fit_rooms)} fit + {len(val_rooms)} validation (all from train)", flush=True)
    rep_dim = model.out_dim + getattr(model, "query_dim", 0)            # maps (+ the model's query answer)
    want = {"R": rep_dim, "S": rep_dim} | ({} if args.no_control else {"B": 0})   # S = semantic probe
    probes = {}
    for s, dim in want.items():
        f = out / f"probe_{s}.pt"
        if (args.reuse_probe or args.eval_rooms == "train") and f.exists():
            probes[s] = OccupancyProbe(dim, args.width, n_out=N_SEM if s == "S" else 1).to(device)
            probes[s].load_state_dict(torch.load(f, map_location=device))
            probes[s].eval()
        else:
            probes[s] = fit_probe(model, fit_rooms, dim, args.steps, args.rooms_per_step, args.queries,
                                  args.width, args.lr, args.seed, tag=s, val_rooms=val_rooms,
                                  n_out=N_SEM if s == "S" else 1, ckpt=out / f"probe_{s}.partial.pt")
            free_gpu()
            torch.save(probes[s].state_dict(), f)
            (out / f"probe_{s}.partial.pt").unlink(missing_ok=True)
    if rep_dim > 0:                                   # object recognition probe (class of each true object)
        f = out / "probe_Oc.pt"
        if (args.reuse_probe or args.eval_rooms == "train") and f.exists():
            probes["Oc"] = ObjectProbe(rep_dim + 1).to(device)
            probes["Oc"].load_state_dict(torch.load(f, map_location=device))
            probes["Oc"].eval()
        else:
            probes["Oc"] = fit_object_probe(model, fit_rooms, rep_dim + 1, steps=2000, val_rooms=val_rooms,
                                            seed=args.seed, ckpt=out / "probe_Oc.partial.pt")
            free_gpu()
            torch.save(probes["Oc"].state_dict(), f)
            (out / "probe_Oc.partial.pt").unlink(missing_ok=True)

    # 4. evaluate
    t0 = time.time()
    rows = []
    scored = train if args.eval_rooms == "train" else test
    if args.rooms:
        a, b = (int(v) if v else None for v in args.rooms.split(":"))
        scored = scored[a:b]
    room_dir = out / f"rooms{sfx}"                     # per-room results: a crash loses at most one room
    room_dir.mkdir(exist_ok=True)
    for i, room in enumerate(scored, 1):
        f = room_dir / f"{room.vid}.json"
        if args.resume and f.exists():
            rows += json.loads(f.read_text())
            continue
        r = score_room(model, probes, room, ks, prior, args.tau)
        f.write_text(json.dumps([{k: (float(v) if isinstance(v, (np.floating, np.integer, float)) else v) for k, v in x.items()}
                                 for x in r]))
        rows += r
        free_gpu()
        print(f"  eval [{i}/{len(scored)}] {room.vid}  ({time.time() - t0:.0f}s)", flush=True)
    if args.rooms:
        print(f"cached rooms {args.rooms}; run again without --rooms to assemble metrics", flush=True)
        return 0
    if args.no_control:
        SERIES.pop("B")

    # 5. save
    with open(out / f"metrics{sfx}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ks, o_iou, _ = curves(rows, "O_iou")
    summary = {"model": run, "n_train": len(train), "n_test": len(test), "scored_rooms": args.eval_rooms,
               "prior": prior,
               "geometric_k95": k_first(ks, o_iou, 0.95), "at_k": {}}
    for s in [s for s in SERIES if s != "O"]:
        _, r, _ = curves(rows, f"{s}_iou")
        rs = r if SERIES[s][3] else smooth(r, args.smooth)
        summary[f"{s}_k95_of_own_k{ks.max()}"] = k_first(ks, rs, 0.95 * rs[-1])  # relative k*: 95% of its own end value
        summary[f"{s}_k95_absolute"] = k_first(ks, rs, 0.95)
    report_ks = sorted({k for k in (1, 5, 10, 20, 50, int(ks.max())) if k in ks})
    for k in report_ks:
        summary["at_k"][int(k)] = {f"{s}_{m}": round(float(curves(rows, f"{s}_{m}")[1][ks == k][0]), 4)
                                   for s in SERIES for m, _ in METRICS}
    if False:   # gap closed needed the oracle-probe G(k), removed (not a fair comparison)
        for k in report_ks:
            a = summary["at_k"][int(k)]
            for m in ("ap", "info", "iou", "obj_found", "obj_auc"):
                d = a[f"G_{m}"] - a[f"B_{m}"]
                a[f"gap_closed_{m}"] = round((a[f"R_{m}"] - a[f"B_{m}"]) / d, 4) if d > 1e-6 else None
    (out / f"summary{sfx}.json").write_text(json.dumps(summary, indent=1))
    (out / f"split{sfx}.json").write_text(json.dumps({"train": [r.vid for r in train], "test": [r.vid for r in test],
                                                "args": vars(args)}, default=str, indent=1))
    label = model.label if getattr(model, "trained", False) else f"Frozen {model.label}"
    plot(rows, label, len(scored), 1 if args.ks else args.smooth, out / f"{run}_performance{sfx}.png",
         "training (in-sample)" if sfx else "held-out")

    print(f"\n{'k':>4} " + " ".join(f"{s + '_' + m:>9}" for s in SERIES for m in ("iou", "unseen")))
    for k in report_ks:
        a = summary["at_k"][int(k)]
        print(f"{k:>4} " + " ".join(f"{a[f'{s}_{m}']:9.3f}" for s in SERIES for m in ("iou", "unseen")))
    print(f"geometric k95 = {summary['geometric_k95']}")
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
