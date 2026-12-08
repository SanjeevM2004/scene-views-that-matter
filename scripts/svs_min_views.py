"""Minimum views per question (oracle K*) and stopping-rule baselines, from svs_eval outputs.

Needs, per selector, svs_eval results at a K ladder plus all 32 views, e.g.
  python scripts/svs_eval.py --questions data/svs/vsi_arkit.jsonl --pack-dir $BASE/arkit_packed \
      --siglip data/svs/siglip --methods all uniform_time fps siglip_topk siglip_mmr \
      --ks 1 2 4 8 16 --out runs/svs/ladder
then (CPU, seconds; add --root/--manifest for the depth-coverage rule):
  python scripts/svs_min_views.py runs/svs/ladder --methods siglip_mmr siglip_topk uniform_time fps \
      --types object_counting object_size_estimation object_abs_distance object_rel_distance room_size_estimation \
      --out runs/svs/min_views
Writes <out>/<method>.json (curves, oracle, matched-budget comparisons), <out>/<method>_kstar.jsonl
(per-question K* labels for a learned "how many" head) and prints a short table. See MIN_VIEWS.md.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from svs import min_views as mv  # noqa: E402
from svs.data import read_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("eval_dir", type=Path)
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--ks", nargs="+", type=int, default=None, help="default: every K file found")
    ap.add_argument("--types", nargs="+", default=None, help="question types to keep (default all)")
    ap.add_argument("--eps", nargs="+", type=float, default=[0.0, 0.1])
    ap.add_argument("--budgets", nargs="+", type=float, default=[2, 4, 6])
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--root", type=Path, default=None, help="raw ARKitScenes 3dod (depth) for the coverage rule")
    ap.add_argument("--manifest", type=Path, default=Path("data/arkit_manifest.jsonl"))
    ap.add_argument("--voxel-m", type=float, default=0.05)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    measure = None
    if args.root:
        from conditioning.coverage import surface_measure_reader
        measure = surface_measure_reader(args.root, read_jsonl(args.manifest), args.voxel_m, "distinct-voxels")

    args.out.mkdir(parents=True, exist_ok=True)
    for method in args.methods:
        ladder = mv.load_ladder(args.eval_dir, method, args.ks)
        if args.types:
            ladder = ladder.subset_types(args.types)
        if len(set(ladder.scans)) == len(ladder):
            print(f"[{method}] no scan field in the records (old svs_eval run?): folds and bootstrap fall back to question IDs")
        if measure is not None:
            missing = mv.attach_coverage(ladder, measure)
            print(f"[{method}] coverage: {missing} questions with missing depth (they never stop early)")
        res = mv.analyze(ladder, method, args.eps, args.budgets, args.draws)
        (args.out / f"{method}.json").write_text(json.dumps(res, indent=1))
        with (args.out / f"{method}_kstar.jsonl").open("w") as f:
            for rec in mv.kstar_records(ladder, args.eps, method):
                f.write(json.dumps(rec) + "\n")
        report(res)


def report(res):
    print(f"\n== {res['method']}: {res['questions']} questions, {res['scans']} scans, K ladder {res['ks']}")
    if not res["confidence_available"]:
        print("   (no confidences in these records: rerun svs_eval to get the confidence rule)")
    print("   fixed K:   " + "  ".join(f"K={r['k']} {r['score']:.3f}" for r in res["fixed"]))
    for r in res["oracle"]:
        print(f"   oracle K* (eps={r['eps']}): views {r['mean_views']:.2f}  score {r['score']:.3f}")
    eps = str(res["oracle"][0]["eps"])
    print(f"   median K* by type (eps={eps}): " + ", ".join(
        f"{t.replace('object_', '')} {d['median_k']:g}" for t, d in res["kstar_by_type"][eps].items()))
    for budget, rules in res["matched_budget"].items():
        print(f"   budget <= {budget} views (thresholds cross-fitted by scan):")
        for name, r in rules.items():
            ci = r["gain_ci95"]
            ci = f"[{ci[0]:+.3f}, {ci[1]:+.3f}]" if ci else "n/a"
            print(f"     {name:11s} views {r['mean_views']:5.2f}  calls {r['mean_vlm_calls']:.2f}  "
                  f"score {r['score']:.3f}  vs fixed-K at same views {r['fixed_k_same_views']:.3f}  "
                  f"gain {r['gain_vs_fixed']:+.3f} {ci}")


if __name__ == "__main__":
    main()
