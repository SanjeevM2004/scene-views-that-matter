"""Compare matched questions and summarize interventions or alternative architectures."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from conditioning.data import write_json
from svs.data import read_jsonl


def compare(reference, variant, matched_compression=False):
    base = {}
    for r in read_jsonl(reference):
        key = (r["qid"], r["selector"], r["k"], r["alpha"])
        if key in base:
            raise ValueError("duplicate reference condition")
        base[key] = r
    groups = defaultdict(list)
    seen = set()
    for r in read_jsonl(variant):
        if matched_compression and r["k"] != 8:
            continue
        reference_k = 4 if matched_compression else r["k"]
        key = (r["qid"], r["selector"], reference_k, r["alpha"])
        if key in seen:
            raise ValueError("duplicate variant condition")
        seen.add(key)
        b = base[key]
        if (r["room"], r["target"], r["split"], r["seed"], r["type"]) != (
            b["room"],
            b["target"],
            b["split"],
            b["seed"],
            b["type"],
        ):
            raise ValueError("unpaired question or seed")
        if (
            r["control"] in {"wrong_guidance", "wrong_selector", "wrong_room"}
            and r["checkpoint"] != b["checkpoint"]
        ):
            raise ValueError("intervention must reuse reference checkpoint")
        if r["control"] != "wrong_room" and r["visual_scan"] != b["visual_scan"]:
            raise ValueError("unmatched scan")
        changed = (r["visual_scan"], r["views"]) != (b["visual_scan"], b["views"])
        if matched_compression:
            if (r["output_length"], b["output_length"]) != (16, 8) or not set(b["views"]) <= set(
                r["views"]
            ):
                raise ValueError("expected nested four/eight-view sets at matching compression")
        elif r["control"] not in {"wrong_selector", "wrong_room"} and changed:
            raise ValueError("unmatched views")
        groups[r["selector"], r["k"], r["alpha"], r["type"]].append((b["score"], r["score"], changed))
    out = []
    for (s, k, a, t), v in sorted(groups.items()):
        ref, var, changed = np.mean(v, axis=0)
        out.append(
            {
                "selector": s,
                "k": k,
                "alpha": a,
                "task": t,
                "eligible": len(v),
                "reference": 100 * ref,
                "variant": 100 * var,
                "delta": 100 * (var - ref),
                "fraction_view_sets_changed": changed,
            }
        )
    by_cell = defaultdict(dict)
    for r in out:
        by_cell[r["selector"], r["k"], r["alpha"]][r["task"]] = r
    macro = []
    for (s, k, a), tasks in sorted(by_cell.items()):
        if len(tasks) == 5:
            macro.append(
                dict(
                    selector=s,
                    k=k,
                    alpha=a,
                    **{
                        key: float(np.mean([r[key] for r in tasks.values()]))
                        for key in ("reference", "variant", "delta")
                    },
                )
            )
    return {"by_task": out, "five_task_mean": macro, "matched_compression": matched_compression}


def check_full(path):
    paired = defaultdict(list)
    for r in read_jsonl(path):
        if r["k"] != 32 or r["views"] != list(range(32)) or r["control"] != "true":
            raise ValueError("expected all 32 canonically ordered views")
        paired[r["qid"], r["alpha"], r["checkpoint"]].append((r["selector"], r["prediction"]))
    if not paired:
        raise ValueError("empty all-view evaluation")
    for records in paired.values():
        if {s for s, _ in records} != {"fps", "mmr", "topk", "uniform"} or len(records) != 4:
            raise ValueError("expected all four selectors exactly once")
        if any(p is None or p != records[0][1] for _, p in records):
            raise ValueError("all-view predictions differ")
    return {"paired_conditions": len(paired), "same_predictions": True}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("predictions", type=Path)
    p.add_argument("--reference", type=Path, help="omit to check 32-view selector invariance")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    write_json(
        args.out,
        compare(args.reference, args.predictions) if args.reference else check_full(args.predictions),
    )
