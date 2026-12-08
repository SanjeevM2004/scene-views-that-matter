"""Evaluate view-selection methods with a frozen VLM: accuracy (MC) / MRA (numeric) vs K.

Step 0 (headroom check, needs only the manifest + packed images):
  python scripts/svs_eval.py --questions data/svs/vsi_arkit.jsonl --pack-dir $BASE/arkit_packed \
      --methods all uniform_time fps random --ks 1 2 4 8 16 --out runs/svs/step0

Full comparison (after SigLIP features, teacher labels and student training):
  python scripts/svs_eval.py --questions data/svs/vsi_arkit.jsonl --pack-dir $BASE/arkit_packed \
      --methods all uniform_time fps random siglip_topk siglip_mmr student_point student_set student_set_adapt \
      --ks 2 4 8 --siglip data/svs/siglip --student-set runs/svs/set_seed0/best.pt \
      --student-point runs/svs/point_seed0/best.pt --out runs/svs/eval_vsi

Per (method, K) a jsonl of per-question results is written (resumable); summary.json and a
printed table give per-type scores, the VSI-style mean over types, and mean views used.
"""
import argparse
import json
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from svs import select as S  # noqa: E402
from svs.data import (SiglipStore, frame_times, is_open, load_questions, load_scenes, load_teacher,  # noqa: E402
                      manifest_poses, prompt)
from svs.metrics import mra, parse_letter, parse_number  # noqa: E402
from svs.model import SetValueNet, fit_datamodel, greedy_select, pose_codes  # noqa: E402

N_VIEWS = 32


class Context:
    def __init__(self, args, dev):
        self.ts = frame_times(args.manifest)
        self.poses = manifest_poses(args.manifest)
        self.scenes = load_scenes(args.scenes)
        self.store = SiglipStore(args.siglip) if args.siglip else None
        self.teacher = load_teacher(args.teacher) if args.teacher else {}
        self.dev = dev
        self.nets = {}
        for key, path in (("set", args.student_set), ("point", args.student_point)):
            if path:
                ck = torch.load(path, map_location=dev)
                net = SetValueNet(**ck["cfg"]).to(dev).eval()
                net.load_state_dict(ck["state"])
                self.nets[key] = net

    def student_inputs(self, net, q):
        s = q["scan"]
        img = torch.from_numpy(np.asarray(self.store.img[s], dtype=np.float32))[None].to(self.dev)
        grid = None
        if net.grid is not None:
            grid = torch.from_numpy(np.asarray(self.store.grid[s], dtype=np.float32))[None].to(self.dev)
        pose = pose_codes(torch.from_numpy(self.poses[s])[None].to(self.dev)).float()
        txt = torch.from_numpy(self.store.text(q["qid"]).astype(np.float32))[None].to(self.dev)
        with torch.no_grad():
            return net.encode_views(img, grid, pose), txt


def choose(ctx, method, q, k, delta=None):
    n = N_VIEWS
    if method == "all":
        return list(range(n))
    if method == "uniform_time":
        return S.uniform_time(ctx.ts[q["scan"]], k)
    if method == "fps":
        return S.fps(n, k)
    if method == "random":
        return S.random_views(n, k, np.random.default_rng(zlib.crc32(q["qid"].encode())))
    if method in ("siglip_topk", "siglip_mmr"):
        img = np.asarray(ctx.store.img[q["scan"]], dtype=np.float32)
        rel = img @ ctx.store.text(q["qid"]).astype(np.float32)
        return S.topk(rel, k) if method == "siglip_topk" else S.mmr(rel, img, k)
    if method == "coverage_gt":
        sc = ctx.scenes[q["scan"]]
        return S.coverage_gt(sc["vis"], q.get("objects", []), k)
    if method == "teacher_dm":
        t = ctx.teacher[q["qid"]]
        _, w = fit_datamodel(t["subsets"], np.maximum(t["logp"], -6.0), n)
        return S.topk(w, k)
    if method == "student_point":
        net = ctx.nets["point"]
        v, txt = ctx.student_inputs(net, q)
        with torch.no_grad():
            return S.topk(net(v, txt)[0].cpu().numpy(), k)
    if method in ("student_set", "student_set_adapt"):
        net = ctx.nets["set"]
        v, txt = ctx.student_inputs(net, q)
        order, _, _ = greedy_select(net, v, txt, k, delta=delta if method == "student_set_adapt" else None)
        return order
    raise ValueError(method)


def score(vlm, qs, sels, batch_size):
    """-> per-question result dicts."""
    res = [None] * len(qs)
    t0 = time.time()
    mc =[i for i, q in enumerate(qs) if not is_open(q)]
    op = [i for i, q in enumerate(qs) if is_open(q)]
    for group, open_ended in ((mc, False), (op, True)):
        for b in range(0, len(group), batch_size):
            idx = group[b: b + batch_size]
            items = [{"qid": qs[i]["qid"], "scan": qs[i]["scan"], "views": sels[i], "prompt": prompt(qs[i], open_ended),
                      "n_options": max(1, len(qs[i]["options"])), "answer_idx": qs[i]["answer_idx"]} for i in idx]
            if open_ended:
                texts, gen_logp = vlm.generate(items, return_scores=True)
                for i, text, g in zip(idx, texts, gen_logp):
                    pred = parse_number(text)
                    res[i] = {"pred_text": text, "pred": pred, "score": mra(pred, qs[i]["answer_value"]),
                              "gen_logp": g}
            else:
                for i, lp in zip(idx, vlm.option_logprobs(items)):
                    p = int(np.argmax(lp))
                    res[i] = {"pred": p, "score": float(p == qs[i]["answer_idx"]),
                              "logp_correct": float(lp[qs[i]["answer_idx"]]),
                              "logp": [float(x) for x in lp]}
            done = sum(r is not None for r in res)
            if (b // batch_size) % 25 == 0:
                el = time.time() - t0
                print(f"    {done}/{len(qs)} questions  {done / max(el, 1e-6):.1f} q/s", flush=True)
    for i, q in enumerate(qs):
        res[i].update({"qid": q["qid"], "scan": q["scan"], "type": q["type"], "views": sels[i],
                       "n_views": len(sels[i])})
    return res


def summarize(rows):
    by_t = defaultdict(list)
    for r in rows:
        by_t[r["type"]].append(r["score"])
    per_type = {t: float(np.mean(v)) for t, v in sorted(by_t.items())}
    return {"per_type": per_type, "mean_over_types": float(np.mean(list(per_type.values()))),
            "mean_over_questions": float(np.mean([r["score"] for r in rows])),
            "mean_views": float(np.mean([r["n_views"] for r in rows])), "n": len(rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", nargs="+", required=True)
    ap.add_argument("--splits", nargs="+", default=None, help="e.g. test (templated) or vsi")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--manifest", default="data/arkit_manifest.jsonl")
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--scenes", default="data/svs/scenes.jsonl")
    ap.add_argument("--siglip", default=None)
    ap.add_argument("--teacher", nargs="*", default=None, help="teacher labels for teacher_dm (test questions)")
    ap.add_argument("--student-set", default=None)
    ap.add_argument("--student-point", default=None)
    ap.add_argument("--methods", nargs="+", default=["all", "uniform_time", "fps", "random"])
    ap.add_argument("--ks", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    ap.add_argument("--deltas", nargs="+", type=float, default=[0.05, 0.1, 0.2, 0.4])
    ap.add_argument("--k-max", type=int, default=8, help="cap for student_set_adapt")
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--upscale", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fake-vlm", action="store_true", help="CPU plumbing test")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    qs = load_questions(args.questions, splits=args.splits, limit=args.limit)
    print(f"{len(qs)} questions", flush=True)
    ctx = Context(args, dev)
    if args.fake_vlm:
        from svs.vlm import FakeVLM
        vlm = FakeVLM()
    else:
        from svs.vlm import PackedViews, QwenVL
        vlm = QwenVL(PackedViews(args.pack_dir, args.upscale), name=args.model)

    args.out.mkdir(parents=True, exist_ok=True)
    summary = json.loads((args.out / "summary.json").read_text()) if (args.out / "summary.json").exists() else {}
    runs = []
    for m in args.methods:
        if m == "all":
            runs.append((m, N_VIEWS, None, f"all_K{N_VIEWS}"))
        elif m == "student_set_adapt":
            runs += [(m, args.k_max, d, f"{m}_d{d}") for d in args.deltas]
        else:
            runs += [(m, k, None, f"{m}_K{k}") for k in args.ks]
    for m, k, delta, name in runs:
        path = args.out / f"{name}.jsonl"
        if path.exists() and len(path.read_text().splitlines()) == len(qs):
            rows = [json.loads(l) for l in path.read_text().splitlines()]
        else:
            sels = [choose(ctx, m, q, k, delta) for q in qs]
            rows = score(vlm, qs, sels, args.batch_size)
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        summary[name] = summarize(rows)
        (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
        s = summary[name]
        print(f"{name:28s} views {s['mean_views']:5.2f}  mean/type {s['mean_over_types']:.3f}  "
              + "  ".join(f"{t.replace('object_', '')[:14]} {v:.3f}" for t, v in s["per_type"].items()), flush=True)


if __name__ == "__main__":
    main()
