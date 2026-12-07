"""Run the proposal end to end from prepared features, or exercise it offline with --smoke."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from conditioning.controls import check_full, compare
from conditioning.data import ALPHAS, KS, StudyData, digest, write_json
from conditioning.report import report
from conditioning.rules import compare as compare_rules
from conditioning.run import check_inputs, configure, provenance, run_eval, train
from conditioning.smoke import create


def study(a):
    if a.smoke:
        a.out.mkdir(parents=True, exist_ok=True)
        fixture = a.out / "synthetic"
        if not fixture.exists():
            create(fixture)
        a.data, a.features, a.manifest = (
            fixture / "study",
            fixture / "siglip",
            fixture / "manifest.jsonl",
        )
        a.extractor = "synthetic-random-features"
        torch.set_num_threads(1)
    device = torch.device(a.device)
    data = StudyData(a.data, a.manifest, a.features)
    meta = provenance(a)
    base_args = {
        "seed": 0,
        "width": 32 if a.smoke else 256,
        "epochs": 1 if a.smoke else 20,
        "patience": 3,
        "batch": 20 if a.smoke else 64,
        "tokens": 8,
        "mode": "mix",
        "ks": list(KS),
        "alphas": list(ALPHAS),
        "base": None,
        "decision": None,
    }

    def fit(name, seed, **changes):
        args = SimpleNamespace(**{**base_args, **changes, "seed": seed, "out": a.out / name})
        ckpt = args.out / f"seed{seed}" / "best.pt"
        done = ckpt.with_name("complete.json")
        if done.exists():
            saved = torch.load(ckpt, map_location="cpu", weights_only=True)
            check_inputs(saved["provenance"], meta)
            if (
                saved["config"] != configure(args, data)
                or digest(ckpt) != json.loads(done.read_text())["sha256"]
            ):
                raise ValueError(f"incompatible completed run: {ckpt}")
        else:
            train(args, data, device, meta)
        return ckpt

    def evaluate(ckpt, name="predictions", splits=("test",), controls=("true",), **settings):
        out = ckpt.parent / name
        args = SimpleNamespace(
            **{
                "ks": None,
                "alphas": None,
                "selectors": None,
                "batch": base_args["batch"],
                **settings,
            },
            checkpoint=ckpt,
            out=out,
            splits=splits,
            controls=controls,
        )
        run_eval(args, data, device, meta)
        return out

    primary = []
    for seed in a.seeds:
        ckpt = fit("primary", seed)
        primary.append(evaluate(ckpt, splits=("selection", "confirm", "test")))
    for metric in ("score", "vsi_score"):
        result = report([p / "test-true.jsonl" for p in primary], metric, 100 if a.smoke else 2000, 0)
        write_json(a.out / f"report-{metric}.json", result)
        print(metric, result["contrasts"][1], flush=True)
    decision = compare_rules(
        *[[p / f"{split}-true.jsonl" for p in primary] for split in ("selection", "confirm")]
    )
    write_json(a.out / "gate-decision.json", decision)
    rule_test = compare_rules(
        *[[p / f"{s}-true.jsonl" for p in primary] for s in ("selection", "confirm", "test")]
    )
    write_json(a.out / "fixed-rules.json", rule_test)
    if not a.extended:
        return
    for seed, p in zip(a.seeds, primary):
        ckpt = p.parent / "best.pt"
        dest = evaluate(
            ckpt, "interventions", controls=("wrong_selector", "wrong_guidance", "wrong_room")
        )
        for c in ("wrong_selector", "wrong_guidance", "wrong_room"):
            write_json(
                dest / f"{c}-paired.json", compare(p / "test-true.jsonl", dest / f"test-{c}.jsonl")
            )
        evaluate(ckpt, "selector-baselines", selectors=["uniform", "topk"], alphas=[0.0, 1.0])
        dest = evaluate(
            ckpt, "all-views", selectors=["uniform", "fps", "topk", "mmr"], ks=[32], alphas=[0.0, 1.0]
        )
        write_json(dest / "invariance.json", check_full(dest / "test-true.jsonl"))
        variants = [
            ("compression16", {"tokens": 16}),
            ("endpoint0", {"ks": [4], "alphas": [0.0]}),
            ("endpoint1", {"ks": [4], "alphas": [1.0]}),
        ]
        for mode in ("question", "mean", "direct", "concat"):
            variants.append((mode, {"ks": [4], "alphas": [0.0], "mode": mode}))
        for name, changes in variants:
            eval_settings = {"ks": [4, 8]} if name == "compression16" else {}
            dest = evaluate(fit(name, seed, **changes), **eval_settings)
            write_json(dest / "paired.json", compare(p / "test-true.jsonl", dest / "test-true.jsonl"))
            if name == "compression16":
                write_json(
                    dest / "matched-compression.json",
                    compare(p / "test-true.jsonl", dest / "test-true.jsonl", matched_compression=True),
                )
        if decision["train_gate"]:
            dest = evaluate(fit("adaptive", seed, base=ckpt, decision=a.out / "gate-decision.json"))
            fixed = next(r["heldout"] for r in rule_test["runs"] if r["seed"] == seed)
            score = json.loads((dest / "test-true.json").read_text())["mean_score"]
            write_json(
                dest / "rules-comparison.json",
                {
                    "adaptive": score,
                    "fixed": fixed,
                    "rules": rule_test["rules"],
                    "adaptive_minus_fixed": [score - x for x in fixed],
                },
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    for arg in ("manifest", "data", "features"):
        p.add_argument("--" + arg, type=Path)
    p.add_argument("--extractor", help="actual SigLIP model ID and revision")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--smoke", action="store_true", help="synthetic data, one epoch, reduced width")
    p.add_argument(
        "--extended",
        action="store_true",
        help="also run controls, appendix models and eligible learned gate",
    )
    args = p.parse_args()
    if not args.smoke and not all((args.manifest, args.data, args.features, args.extractor)):
        p.error("real runs require --manifest --data --features --extractor")
    if len(args.seeds) != len(set(args.seeds)):
        p.error("--seeds must be distinct")
    study(args)
