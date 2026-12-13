"""Three simple figures: what our model (dinov2_depth_fuse) does that the control and the state of the art cannot.

  1  hidden objects found: ours vs. position-only control vs. VGGT-1B (state of the art, zero-shot),
     (a) at k = 5 by how much of the object the views saw, (b) room average vs. k
  2  one example: an object the 5 views saw only partly, in a frame the model never got
  3  depth from RGB + pose (no depth sensor at test time)
  4  completion vs. noise per object, and found rate vs. a stricter noise rule with 95% CIs (room bootstrap)
  5  one real scene per method: a frame the model never got, hidden surface / noise marked, object boxes
     green (found) or red (missed)
Methods: ours, VGGT-style model trained on the same rooms (dinov2_vggtmini), position-only control, VGGT-1B.

  python experiments/what_we_can_do.py
Needs: experiments/plots/objects_k5.json (python experiments/qualitative.py --exp 4) and the VGGT cache
results/sota/vggt/ (eval/sota_vggt.py). Plots: experiments/plots/main/
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from eval.probe import OccupancyProbe  # noqa: E402
from models import get_model  # noqa: E402
from utils.depth import sensor_depth  # noqa: E402
from utils.object_eval import ALPHA, PREC, room_objects  # noqa: E402
from utils.room import Room  # noqa: E402
from utils.scene_viz import (draw_box, dt_to_given, expected_depth, far_frames, frame_sees,  # noqa: E402
                             object_boxes_aligned, object_rows, predict, show_frame, upright_k)
from utils.voxels import pack_keys  # noqa: E402

plt.rcParams.update({"font.size": 16, "axes.titlesize": 18, "axes.labelsize": 16, "legend.fontsize": 15})
PACKS = ROOT / "data" / "processed" / "packs"
RUN = ROOT / "results" / "performance" / "dinov2_depth_fuse"
VGGT = ROOT / "results" / "sota" / "vggt"
OUT = Path(__file__).resolve().parent / "plots" / "main"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
K = 5
COL = {"ours": "#d1495b", "control": "#9a9a9a", "vggt": "#2a7de1", "trained": "#7b2cbf",
       "vggt_f": "#00a6a6", "cut3r_f": "#e58e00", "point3r_f": "#6a994e",
       "vggt_ft": "#80d3d3", "cut3r_ft": "#f5c77f", "point3r_ft": "#b5cca6"}
NAME = {"ours": "Ours", "control": "Control: camera layout only", "vggt": "VGGT-1B (state of the art, zero-shot)",
        "trained": "VGGT architecture + our losses",
        "vggt_f": "VGGT, paper recipe, retrained", "cut3r_f": "CUT3R, paper recipe, retrained",
        "point3r_f": "Point3R, paper recipe, retrained",
        "vggt_ft": "VGGT retrained, true poses", "cut3r_ft": "CUT3R retrained, true poses",
        "point3r_ft": "Point3R retrained, true poses"}
METHODS = ("vggt", "trained", "control", "ours")
RUN_T = ROOT / "results" / "performance" / "dinov2_vggtmini"
BINS = [(0.0, 0.001, "not seen at all\n(0%)"), (0.001, 0.35, "barely seen\n(1-35%)"),
        (0.35, ALPHA, "partly seen\n(35-70%)")]


def vggt_pred(rm, k):
    """VGGT's occupied voxels for the first k views -> boolean over room.X and over room._extra_X."""
    z = np.load(VGGT / f"{rm.vid}_w518.npz")
    keys = z[f"k{k}"]
    s = float(np.load(rm.pack / "pack.npz")["voxel"])
    kx = pack_keys(np.floor(rm.X.cpu().numpy() / s).astype(np.int64))
    E = rm._extra_X.cpu().numpy()
    ke = pack_keys(np.floor(E / s).astype(np.int64)) if len(E) else np.zeros(0, np.int64)
    return np.isin(kx, keys), np.isin(ke, keys)


def vggt_objects(rm, k):
    room_objects(rm)
    P, PE = vggt_pred(rm, k)
    cs, _ = rm.observed_counts(np.arange(k))
    return object_rows(rm, dict(P=P, PE=PE, seen=cs > 0, objs=room_objects(rm))), dict(P=P, PE=PE)


# ------------------------------------------------------------------ figure 1
def fig1(test, objs):
    by_room = {}
    for vid in test:
        rm = Room(PACKS / vid, DEV, None)
        rows, _ = vggt_objects(rm, K)
        by_room[vid] = rows
        del rm
        gc.collect()
    tr = {(o["vid"], o["i"]): o for o in json.loads(NOISE.read_text())["rows"]["trained"]}
    for o in objs:
        o["found_V"] = by_room[o["vid"]][o["i"]]["found"]
        t = tr[(o["vid"], o["i"])]
        o["found_T"] = bool(t["cov"] >= ALPHA and t["prec"] >= PREC)
    hid = [o for o in objs if o["hidden"]]
    fig, ax = plt.subplots(1, 2, figsize=(24, 9), gridspec_kw={"width_ratios": [1.3, 1]})
    a = ax[0]
    x = np.arange(len(BINS))
    w = 0.2
    for j, (key, f) in enumerate((("vggt", "found_V"), ("trained", "found_T"), ("control", "found_B"),
                                  ("ours", "found"))):
        v = [np.mean([o[f] for o in hid if lo <= o["vis"] < hi]) for lo, hi, _ in BINS]
        a.bar(x + (j - 1.5) * w, v, w * 0.95, color=COL[key], label=NAME[key])
        for xi, vi in zip(x + (j - 1.5) * w, v):
            a.text(xi, vi + 0.015, f"{vi:.0%}", ha="center", fontsize=14, weight="bold" if key == "ours" else None)
    a.set_xticks(x, [f"{n}\n{sum(lo <= o['vis'] < hi for o in hid)} objects" for lo, hi, n in BINS])
    a.set_ylabel("objects found")
    a.set_ylim(0, 0.8)
    a.set_yticks([0, 0.2, 0.4, 0.6, 0.8], ["0%", "20%", "40%", "60%", "80%"])
    a.set_title(f"Given {K} frames: how much of the object did they see?")
    a.legend(loc="upper left", frameon=False)
    a.spines[["top", "right"]].set_visible(False)
    # (b) room average vs. k from the evaluation summaries
    a = ax[1]
    s_o = json.loads((RUN / "summary.json").read_text())["at_k"]
    s_v = json.loads((ROOT / "results" / "performance" / "sota_vggt_w518" / "summary.json").read_text())["at_k"]
    ks = [k for k in (2, 3, 5, 10, 15, 20) if str(k) in s_o and str(k) in s_v]
    s_t = json.loads((RUN_T / "summary.json").read_text())["at_k"]
    ks = [k for k in ks if str(k) in s_t]
    a.plot(ks, [s_v[str(k)]["obj_hidden"] for k in ks], "o-", lw=3, ms=9, color=COL["vggt"], label=NAME["vggt"])
    a.plot(ks, [s_t[str(k)]["R_obj_hidden"] for k in ks], "o-", lw=3, ms=9, color=COL["trained"], label=NAME["trained"])
    a.plot(ks, [s_o[str(k)]["B_obj_hidden"] for k in ks], "o-", lw=3, ms=9, color=COL["control"], label=NAME["control"])
    a.plot(ks, [s_o[str(k)]["R_obj_hidden"] for k in ks], "o-", lw=3, ms=9, color=COL["ours"], label=NAME["ours"])
    for k in (5, 20):
        a.annotate(f"{s_o[str(k)]['R_obj_hidden']:.0%}", (k, s_o[str(k)]["R_obj_hidden"]), xytext=(0, 12),
                   textcoords="offset points", ha="center", color=COL["ours"], weight="bold")
    a.set_xlabel("number of frames given")
    a.set_ylabel("objects not fully seen that were found")
    a.set_ylim(0, 0.8)
    a.set_yticks([0, 0.2, 0.4, 0.6, 0.8], ["0%", "20%", "40%", "60%", "80%"])
    a.set_xticks(ks)
    a.set_title("All objects the frames did not fully see")
    a.spines[["top", "right"]].set_visible(False)
    a.grid(alpha=0.3)
    fig.suptitle("Finding objects the camera did not fully see (20 test rooms)", fontsize=22, weight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "1_hidden_objects.png", dpi=130)
    plt.close(fig)
    return hid


# ------------------------------------------------------------------ figure 2
def fig2(objs, model, probes, seed=0):
    pool = [o for o in objs if 0.35 <= o["vis"] < ALPHA and o["found"] and not o["found_B"] and not o["found_V"]]
    o = pool[np.random.default_rng(seed).integers(len(pool))]
    rm = Room(PACKS / o["vid"], DEV, model.token_cache)
    S = list(range(K))
    preds = {"ours": predict(rm, model, probes["R"], S), "control": predict(rm, None, probes["B"], S)}
    rows_v, pv = vggt_objects(rm, K)
    preds["vggt"] = pv
    box = object_boxes_aligned(rm)[o["i"]]
    row = object_rows(rm, preds["ours"])[o["i"]]
    s, e = row["surf"], row["extra"]
    cand = far_frames(rm, S, 2.0)
    f = int(max(cand, key=lambda j: np.isin(frame_sees(rm, j), s).sum()))
    fig = plt.figure(figsize=(24, 13))
    gs = fig.add_gridspec(2, 15, height_ratios=[0.55, 1])
    for c, sv in enumerate(S):
        a = fig.add_subplot(gs[0, 3 * c:3 * c + 3])
        to_img = show_frame(a, rm, sv)
        draw_box(a, to_img, box, color="yellow", lw=2, ls="--")
        n = int(np.isin(frame_sees(rm, sv), s).sum())
        a.set_title(f"given frame {c + 1}: sees {n / (len(s) + len(e)):.0%}", fontsize=14)
    E = rm._extra_X.cpu().numpy()
    occ = rm.occ
    for c, key in enumerate(("vggt", "control", "ours")):
        a = fig.add_subplot(gs[1, 5 * c:5 * c + 5])
        to_img = show_frame(a, rm, f)
        P, PE = preds[key]["P"][: len(occ)], preds[key]["PE"]
        cov = (P[s].sum() + PE[e].sum()) / (len(s) + len(e))
        hit = np.r_[occ[s[P[s]]], E[e[PE[e]]] if len(e) else np.zeros((0, 3))]
        miss = np.r_[occ[s[~P[s]]], E[e[~PE[e]]] if len(e) else np.zeros((0, 3))]
        for pts, colr in ((miss, "#ff9f1c"), (hit, "#2ec4b6")):
            uv, ok = to_img(pts)
            a.scatter(uv[ok, 0], uv[ok, 1], s=40, c=colr, edgecolors="k", linewidths=0.4)
        draw_box(a, to_img, box, color="white", lw=1.5)
        found = {"ours": o["found"], "control": o["found_B"], "vggt": o["found_V"]}[key]
        prec = {"ours": o["prec"], "control": o["prec_B"], "vggt": rows_v[o["i"]]["prec"]}[key]
        why = "completes it" if found else ("covers too little" if cov < ALPHA else "also fills the empty space around it")
        a.set_title(f"{NAME[key]}\n{'FOUND' if found else 'not found'}: {why}\ncovers {cov:.0%}, {prec:.0%} precise nearby",
                    color=COL[key] if key != "control" else "#555555", weight="bold", fontsize=16)
    fig.text(0.5, 0.005, "teal = object surface predicted, orange = missed, white box = the real object. Found = "
             "covers >= 70% AND >= 50% of nearby predictions are real.\n"
             f"Bottom: a frame the model never got ({dt_to_given(rm, f, S):.0f} s from the given frames). "
             "Example drawn at random among the objects ours found and both others missed.",
             ha="center", fontsize=14)
    fig.suptitle(f"The {K} frames saw only {o['vis']:.0%} of this {o['label']} (yellow box, drawn through walls)."
                 f" Who completes it?", fontsize=21, weight="bold")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(OUT / "2_example.png", dpi=110)
    plt.close(fig)
    print(f"example: room {o['vid']} {o['label']} vis {o['vis']:.2f} (random pick from {len(pool)} objects "
          f"ours found and both others missed)")


# ------------------------------------------------------------------ figure 3
@torch.no_grad()
def fig3(model, vid="42898521", frames=(0, 3)):
    rm = Room(PACKS / vid, DEV, model.token_cache)
    rep = model(rm.views(np.arange(10)))
    d = expected_depth(rep["depth"].cpu().numpy())
    lid = sensor_depth(rm.pack)
    A = json.loads((Path(__file__).resolve().parent / "plots" / "trained" / "A_depth.json").read_text())["rows"]
    ours, prior = np.mean([r["ours"]["absrel"] for r in A]), np.mean([r["loc"]["absrel"] for r in A])
    k = upright_k(rm)
    fig, ax = plt.subplots(len(frames), 3, figsize=(16, 10.5 * len(frames) / 2 + 1))
    for r, f in enumerate(frames):
        show_frame(ax[r, 0], rm, f)
        ax[r, 1].imshow(np.rot90(np.where(lid[f] > 0, lid[f], np.nan), k), cmap="turbo", vmin=0.3, vmax=6)
        h = ax[r, 2].imshow(np.rot90(d[f], k), cmap="turbo", vmin=0.3, vmax=6)
        for a in ax[r]:
            a.set_xticks([]); a.set_yticks([])
    ax[0, 0].set_title("camera image (input)")
    ax[0, 1].set_title("LiDAR depth (not given)")
    ax[0, 2].set_title("Ours: depth from the image")
    fig.colorbar(h, ax=ax.ravel().tolist(), shrink=0.6, label="depth (m)")
    fig.suptitle(f"Depth without a depth sensor: error {ours:.0%} vs. {prior:.0%} for a room-average guess",
                 fontsize=19, weight="bold")
    fig.savefig(OUT / "3_depth.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ figure 4: completion vs. noise, with uncertainty
NOISE = Path(__file__).resolve().parent / "plots" / "noise_check_k5.json"


def load_models():
    """Our model + its probes (R ours, B control) and the trained VGGT-style model + its own probe (T)."""
    models = {"ours": get_model("dinov2_depth_fuse").to(DEV).eval(),
              "trained": get_model("dinov2_vggtmini").to(DEV).eval()}
    probes = {}
    for s, run, dim in (("R", RUN, models["ours"].out_dim + models["ours"].query_dim), ("B", RUN, 0),
                        ("T", RUN_T, models["trained"].out_dim + models["trained"].query_dim)):
        probes[s] = OccupancyProbe(dim, 128).to(DEV)
        probes[s].load_state_dict(torch.load(run / f"probe_{s if s != 'T' else 'R'}.pt", map_location=DEV))
        probes[s].eval()
    return models, probes


def all_preds(rm, models, probes, S, which=METHODS):
    """Predictions of every method for views S. Each: P (room.X), PE (room._extra_X), seen, seen_free, objs."""
    out = {}
    if "ours" in which:
        out["ours"] = predict(rm, models["ours"], probes["R"], S)
    if "trained" in which:
        out["trained"] = predict(rm, models["trained"], probes["T"], S)
    if "control" in which:
        out["control"] = predict(rm, None, probes["B"], S)
    if "vggt" in which:
        P, PE = vggt_pred(rm, len(S))
        cs, cf = rm.observed_counts(np.asarray(S))
        out["vggt"] = dict(P=P, PE=PE, seen=cs > 0, seen_free=cf > 0, objs=room_objects(rm))
    for r in out.values():
        r.pop("rep", None)
    return out


@torch.no_grad()
def noise_check(test, models, probes, which):
    """Per object (all test rooms, k = K): coverage and local precision per method, plus room-wide precision of
    surface predictions. Cached in plots/noise_check_k5.json; only the methods in `which` are (re)computed."""
    d = json.loads(NOISE.read_text()) if NOISE.exists() else dict(rows={}, room_prec={}, room_fa={})
    for m in which:
        d["rows"][m], d["room_prec"][m], d["room_fa"][m] = [], [], []
    for vid in test:
        rm = Room(PACKS / vid, DEV, models["ours"].token_cache)
        y = rm.y.cpu().numpy() == 1
        for m, res in all_preds(rm, models, probes, list(range(K)), which).items():
            d["rows"][m] += [dict(vid=vid, i=i, vis=float(o["vis"]), cov=float(o["cov"]), prec=float(o["prec"]))
                             for i, o in enumerate(object_rows(rm, res))]
            P = res["P"]
            d["room_prec"][m].append(float((P & y).sum() / max(P.sum(), 1)))
            d["room_fa"][m].append(float((P & ~y).sum() / max(y.sum(), 1)))
        del rm
        gc.collect()
        torch.cuda.empty_cache()
    NOISE.write_text(json.dumps(d))


STORY_T = "about as complete and clean as ours"


def found_rate(objs, t):
    return np.mean([o["cov"] >= ALPHA and o["prec"] >= t for o in objs]) if objs else np.nan


def fig4(n_boot=2000, seed=0):
    d = json.loads(NOISE.read_text())
    part = {m: [o for o in d["rows"][m] if 0.35 <= o["vis"] < ALPHA] for m in d["rows"]}
    rooms = sorted({o["vid"] for o in part["ours"]})
    by_room = {m: {v: [o for o in part[m] if o["vid"] == v] for v in rooms} for m in part}
    ts = np.round(np.arange(0.5, 0.81, 0.05), 2)
    rng = np.random.default_rng(seed)
    boot = {m: np.zeros((n_boot, len(ts))) for m in part}
    for b in range(n_boot):                                       # resample ROOMS (objects in a room are not independent)
        pick = rng.choice(rooms, len(rooms), replace=True)
        for m in part:
            objs = [o for v in pick for o in by_room[m][v]]
            boot[m][b] = [found_rate(objs, t) for t in ts]
    fig = plt.figure(figsize=(34, 9.5))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 1, 1.5], wspace=0.28)
    order = METHODS
    story = {"vggt": "incomplete: rebuilds only what it sees", "control": "complete but noisy",
             "trained": STORY_T, "ours": "complete AND cleaner than the control"}
    for c, m in enumerate(order):
        a = fig.add_subplot(gs[0, c])
        a.add_patch(plt.Rectangle((0.5, ALPHA), 0.5, 1.05 - ALPHA, color="#2ec4b6", alpha=0.15, lw=0))
        a.text(0.98, 1.02, "found", ha="right", va="top", fontsize=15, color="#138a7f", weight="bold")
        x = np.array([o["prec"] for o in part[m]])
        y = np.array([o["cov"] for o in part[m]])
        a.scatter(x, y, s=60, color=COL[m], alpha=0.65, edgecolors="white", linewidths=0.6)
        a.scatter([np.median(x)], [np.median(y)], s=420, marker="X", color="k", zorder=5, label="median object")
        a.axvline(0.5, color="k", lw=1, ls=":")
        a.axhline(ALPHA, color="k", lw=1, ls=":")
        a.set_xlim(0, 1.0); a.set_ylim(0, 1.05)
        a.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
        a.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
        a.set_xlabel("clean: nearby predictions that are real")
        if c == 0:
            a.set_ylabel("complete: share of the object predicted")
            a.legend(loc="lower left", fontsize=13)
        a.set_title(f"{NAME[m]}\n{story[m]}", color=COL[m] if m != "control" else "#555555", weight="bold", fontsize=17)
        a.spines[["top", "right"]].set_visible(False)
    a = fig.add_subplot(gs[0, 4])
    for m in order:
        mean = [found_rate(part[m], t) for t in ts]
        lo, hi = np.percentile(boot[m], [2.5, 97.5], axis=0)
        a.fill_between(ts, lo, hi, color=COL[m], alpha=0.15, lw=0)
        a.plot(ts, mean, "o-", color=COL[m], lw=3, ms=8, label=NAME[m])
    diffs = {r: boot["ours"] - boot[r] for r in ("trained", "control")}
    lines = ["ours minus ..., points [95% CI]"]
    for j, t in enumerate(ts):
        if t in (0.5, 0.6, 0.7):
            parts = []
            for r, lab in (("trained", "trained VGGT"), ("control", "control")):
                dl, dh = np.percentile(diffs[r][:, j], [2.5, 97.5])
                dm = found_rate(part["ours"], t) - found_rate(part[r], t)
                parts.append(f"{lab} {dm * 100:+.0f} [{dl * 100:+.0f}, {dh * 100:+.0f}]")
            lines.append(f"rule {t:.0%}:  " + ",  ".join(parts))
    a.text(0.5, -0.24, "\n".join(lines), transform=a.transAxes, ha="center", va="top", fontsize=13,
           family="monospace", bbox=dict(boxstyle="round", fc="white", ec="#cccccc"))
    a.set_xlabel("how strict: nearby predictions that must be real")
    a.set_ylabel("partly seen objects found")
    a.set_xticks([0.5, 0.6, 0.7, 0.8], ["50%\n(used)", "60%", "70%", "80%"])
    a.set_yticks([0, 0.2, 0.4, 0.6, 0.8], ["0%", "20%", "40%", "60%", "80%"])
    a.set_ylim(0, 0.85)
    a.grid(alpha=0.3)
    a.legend(loc="upper right", fontsize=13)
    a.set_title("Stricter noise rule: ours ties the trained VGGT,\nbeats the control (band = 95% CI over rooms)",
                fontsize=17)
    a.spines[["top", "right"]].set_visible(False)
    n = len(part["ours"])
    fig.suptitle(f"Completion vs. noise for the {n} objects that {K} frames saw only partly (35-70%), 20 test rooms",
                 fontsize=21, weight="bold")
    fig.savefig(OUT / "4_completion_vs_noise.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    for j, t in enumerate(ts):
        ci = {r: np.percentile(diffs[r][:, j], [2.5, 97.5]) for r in diffs}
        print(f"thr {t:.2f}: " + " ".join(f"{m} {found_rate(part[m], t):.2f}" for m in order) + " | " +
              " ".join(f"ours-{r} CI [{c[0]:+.2f}, {c[1]:+.2f}]" for r, c in ci.items()))
    for m in order:
        print(m, "median cov %.2f prec %.2f" % (np.median([o["cov"] for o in part[m]]),
                                                np.median([o["prec"] for o in part[m]])),
              "room-wide precision %.3f" % np.mean(d["room_prec"][m]))


# ------------------------------------------------------------------ figure 5: one real scene, every method
C_HIT, C_MISS, C_FA = "#2ec4b6", "#ff9f1c", "#ff2bd6"
K5 = 20          # frames given in the scene figures (drawn at random, as in experiments/fair_eval.py)
OWN_THR = {"vggt": 0.5}


def scene_frames(rm, vid, seed=0):
    """Random given frames (fair_eval protocol) and the candidate reference frames: >= 2 s from them and >= 30% of
    the surface they see already seen by the given frames."""
    from fair_eval import MIN_OVERLAP, given_frames
    S = given_frames(vid, len(rm.names), K5, seed)
    cs, _ = rm.observed_counts(S)
    seen = cs > 0
    cand = [int(f) for f in far_frames(rm, S, 2.0)
            if len(frame_sees(rm, f)) and seen[frame_sees(rm, f)].mean() >= MIN_OVERLAP]
    return S, seen, cand


def pick_scene(rm, vid):
    """Among the candidate reference frames, the one showing the most partly seen objects (20-70% seen by the given
    frames, >= 30% of the object in view). Neutral: looks at no prediction. Returns (frame, score)."""
    S, seen, cand = scene_frames(rm, vid)
    objs = [o for o in room_objects(rm) if len(o["surf"]) >= 10
            and 0.2 <= seen[o["surf"]].sum() / (len(o["surf"]) + len(o["extra"])) < ALPHA]
    best = (-1, -1)
    for f in cand:
        fs = frame_sees(rm, f)
        sc = sum(np.isin(o["surf"], fs).mean() >= 0.3 for o in objs) + 1e-4 * len(fs)
        best = max(best, (sc, f))
    return best[1], best[0]


def scene_preds(rm, vid, S, models, probes):
    """Probabilities over room.X per method (VGGT-1B: 0/1 from its random-frame cache, if it exists)."""
    from fair_eval import VCACHE
    out = {"ours": predict(rm, models["ours"], probes["R"], list(S)),
           "trained": predict(rm, models["trained"], probes["T"], list(S)),
           "control": predict(rm, None, probes["B"], list(S))}
    tj = ROOT / "results" / "fair_eval" / "tuned.json"
    tuned = json.loads(tj.read_text())["thresholds"].get(str(K5), {}) if tj.exists() else {}
    for m in out:
        OWN_THR[m] = float(tuned.get(m, out[m]["thr"]))     # threshold tuned on TRAINING rooms (fair_eval --phase tune)
    out = {m: r["p"] for m, r in out.items()}
    vc = VCACHE / f"{vid}.npz"
    if vc.exists() and f"k{K5}_s0" in np.load(vc):
        s = float(np.load(rm.pack / "pack.npz")["voxel"])
        keys = pack_keys(np.floor(rm.X.cpu().numpy() / s).astype(np.int64))
        out["vggt"] = np.isin(keys, np.load(vc)[f"k{K5}_s0"]).astype(float)
    return out


def fig5(vid, f, models, probes):
    from fair_eval import SHELL
    rm = Room(PACKS / vid, DEV, models["ours"].token_cache)
    S, seen, _ = scene_frames(rm, vid)
    _, cf = rm.observed_counts(S)
    seen_free = cf > 0
    probs = scene_preds(rm, vid, S, models, probes)
    meths = [m for m in METHODS if m in probs]
    objs, boxes = room_objects(rm), object_boxes_aligned(rm)
    n_occ = len(rm.occ)
    occ_f, free_f = frame_sees(rm, f, "occ"), frame_sees(rm, f, "free")
    occ_u, free_u = occ_f[~seen[occ_f]], free_f[~seen_free[free_f]]       # what frame f sees and S did not
    Fu = rm.free[free_u]
    in_view = []
    for i, o in enumerate(objs):
        vis = seen[o["surf"]].sum() / (len(o["surf"]) + len(o["extra"]))
        s_u = np.intersect1d(o["surf"], occ_u)
        if 0.2 <= vis < ALPHA and np.isin(o["surf"], occ_f).mean() >= 0.3 and len(s_u) >= 10:
            c, R, h = (np.array(boxes[i][k]) for k in ("centroid", "R", "half"))
            near = free_u[(np.abs((Fu - c) @ R) <= h + SHELL).all(1)]
            in_view.append((i, s_u, near, vis))
    nrow = (len(meths) + 1) // 2
    fig = plt.figure(figsize=(26, 8 + 11.5 * nrow))
    per = (len(S) + 1) // 2                                  # thumbnails: two rows
    gs = fig.add_gridspec(2 + nrow, 2 * per, height_ratios=[0.3, 0.3] + [1] * nrow, hspace=0.18, wspace=0.08)
    for c, sv in enumerate(S):
        a = fig.add_subplot(gs[c // per, 2 * (c % per):2 * (c % per) + 2])
        show_frame(a, rm, sv)
        a.set_title(f"given {c + 1}", fontsize=12)
    for n, m in enumerate(meths):
        a = fig.add_subplot(gs[2 + n // 2, per * (n % 2):per * (n % 2) + per])
        to_img = show_frame(a, rm, f)
        t = OWN_THR[m]
        P = probs[m] >= t
        hit, miss = occ_u[P[occ_u]], occ_u[~P[occ_u]]
        fa = free_u[P[n_occ + free_u]]
        for pts, colr, mk in ((rm.occ[miss], C_MISS, "o"), (rm.occ[hit], C_HIT, "o"), (rm.free[fa], C_FA, "x")):
            uv, ok = to_img(pts)
            a.scatter(uv[ok, 0], uv[ok, 1], s=20, c=colr, marker=mk, lw=0.9 if mk == "x" else 0.3,
                      edgecolors="k" if mk == "o" else None, alpha=0.9)
        nf = 0
        H, W = a.get_ylim()[0], a.get_xlim()[1]
        for i, s_u, near, vis in in_view:
            box = float(probs[m][s_u].mean())
            emp = float(probs[m][n_occ + near].mean()) if len(near) else 0.0
            ok_ = box >= t and emp < t
            nf += ok_
            draw_box(a, to_img, boxes[i], color="#00e676" if ok_ else "#ff1744", lw=3.5 if ok_ else 2.5,
                     ls="-" if ok_ else "--")
            uv, front = to_img(np.array(boxes[i]["centroid"])[None])
            if front[0]:
                a.text(np.clip(uv[0, 0], 60, W - 60), np.clip(uv[0, 1], 25, H - 25),
                       f"{objs[i]['label']}\nin {box:.2f} / out {emp:.2f}", fontsize=12, ha="center", va="center",
                       weight="bold", color="white",
                       bbox=dict(fc="#00a152" if ok_ else "#c4001d", ec="none", alpha=0.85, pad=1.5))
        prec = len(hit) / max(len(hit) + len(fa), 1)
        a.set_title(f"{NAME[m]}  (threshold {t:.2f}, tuned on training rooms)\nfound {nf} of {len(in_view)}  |  filled {len(hit) / max(len(occ_u), 1):.0%}"
                    f" of the hidden surface  |  {prec:.0%} of the fill is real",
                    color=COL[m] if m != "control" else "#555555", weight="bold", fontsize=16)
    ov = seen[occ_f].mean()
    fig.text(0.5, 0.06, f"Reference frame: never given, {dt_to_given(rm, f, S):.0f} s from the given frames, "
             f"{ov:.0%} of what it sees was already seen by them. Only what the given frames did NOT see is marked.\n"
             "teal = hidden surface filled in correctly   orange = hidden surface missed   magenta x = empty space "
             "marked as surface (noise)\nBox: in = mean probability on the object's hidden surface, out = mean "
             "probability on empty space in / within 30 cm of the box.  Green = in >= threshold AND out < threshold.",
             ha="center", fontsize=15)
    fig.suptitle(f"What each method fills in from {K5} random frames", fontsize=24, weight="bold", y=0.93)
    fig.savefig(OUT / f"5_scene_{vid}.png", dpi=95, bbox_inches="tight")
    plt.close(fig)
    print(f"scene {vid} frame {f}: objects {len(in_view)}, methods {meths}")
    del rm
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = __import__("argparse").ArgumentParser()
    ap.add_argument("--figs", default="1,2,3,4,5", help="which figures to make, e.g. 4,5")
    ap.add_argument("--scenes", default="", help="figure 5 rooms as vid:frame,... (default: pick 3 automatically)")
    args = ap.parse_args()
    figs = set(args.figs.split(","))
    OUT.mkdir(parents=True, exist_ok=True)
    objs = json.loads((Path(__file__).resolve().parent / "plots" / "objects_k5.json").read_text())
    test = json.loads((RUN / "split.json").read_text())["test"]
    have = set(json.loads(NOISE.read_text())["rows"]) if NOISE.exists() else set()
    missing = [m for m in METHODS if m not in have] if figs & {"1", "2", "4"} else []
    models = probes = None
    if figs & {"2", "3", "5"} or missing:
        models, probes = load_models()
    if missing:
        noise_check(test, models, probes, missing)
    if figs & {"1", "2"}:
        hid = fig1(test, objs)
        for lo, hi, n in BINS:
            m = [o for o in hid if lo <= o["vis"] < hi]
            print(n.replace("\n", " "), len(m), " ".join(f"{k} %.2f" % np.mean([o[f] for o in m]) for k, f in
                  (("ours", "found"), ("trained", "found_T"), ("control", "found_B"), ("vggt", "found_V"))))
    if "2" in figs:
        fig2(objs, models["ours"], probes)
    if "3" in figs:
        fig3(models["ours"])
    if "4" in figs:
        fig4()
    if "5" in figs:
        if args.scenes:
            scenes = [(v, int(f)) for v, f in (x.split(":") for x in args.scenes.split(","))]
        else:
            cand = []
            for vid in test:
                rm = Room(PACKS / vid, DEV, None)
                f, sc = pick_scene(rm, vid)
                cand.append((sc, vid, f))
                del rm
                gc.collect()
            scenes = [(v, f) for _, v, f in sorted(cand, reverse=True)[:3]]
            print("picked scenes:", scenes)
        for vid, f in scenes:
            fig5(vid, f, models, probes)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
