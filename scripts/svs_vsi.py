"""VSI-Bench -> ARKitScenes questions mapped onto our manifest scans (CPU, needs internet).

  python scripts/svs_vsi.py --manifest data/arkit_manifest.jsonl --out data/svs/vsi_arkit.jsonl

Drops appearance_order and route_planning: they depend on the video's time order, and
our 32 candidate views are spread out in space, not in time. Prints the schema and one
example per question type so our templates (svs/qa.py) can be compared with VSI phrasing.
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from svs.qa import NUMERIC_TYPES  # noqa: E402

DROP = ("obj_appearance_order", "object_appearance_order", "route_planning", "route_plan")


def norm_type(t: str) -> str:
    t = t.strip().lower()
    return {"object_rel_direction_medium": "object_rel_direction_medium"}.get(t, t)


def strip_letter(opt: str) -> str:
    return re.sub(r"^\s*[A-H][\.\)]\s*", "", opt).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, default=Path("data/arkit_manifest.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/svs/vsi_arkit.jsonl"))
    ap.add_argument("--hf-name", default="nyu-visionx/VSI-Bench")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    from datasets import load_dataset
    ds = load_dataset(args.hf_name, split=args.split, revision=args.revision)
    print("columns:", ds.column_names, "| rows:", len(ds))
    print("datasets:", Counter(ds["dataset"]))

    records = [json.loads(l) for l in args.manifest.read_text().splitlines() if l.strip()]
    by_vid = {r["video_id"]: (i, r["fold"]) for i, r in enumerate(records)}

    out, missing, kept, shown = [], Counter(), Counter(), set()
    for row in ds:
        if str(row["dataset"]).lower() != "arkitscenes":
            continue
        t = norm_type(row["question_type"])
        if t in DROP:
            continue
        vid = str(row["scene_name"]).strip()
        if vid not in by_vid:
            missing[vid] += 1
            continue
        scan, fold = by_vid[vid]
        opts = [strip_letter(o) for o in (row.get("options") or [])]
        gt = str(row["ground_truth"]).strip()
        q = {"qid": f"vsi_{row['id']}", "scan": scan, "video_id": vid, "fold": fold, "split": "vsi", "type": t,
             "question": row["question"], "options": opts}
        if opts:
            q["answer_idx"] = "ABCDEFGH".index(gt[0].upper()) if gt[:1].upper() in "ABCDEFGH" and len(gt) <= 2 \
                else [o.lower() for o in opts].index(gt.lower())
            q["answer_value"] = None
        else:
            q["answer_idx"] = None
            q["answer_value"] = float(gt)
        if t not in NUMERIC_TYPES and not opts:
            print("WARNING: non-numeric type without options:", t, row)
        out.append(q)
        kept[t] += 1
        if t not in shown:
            shown.add(t)
            print(f"\n[{t}] {row['question']}\n  options={row.get('options')} gt={gt}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for q in out:
            f.write(json.dumps(q) + "\n")
    print(f"\nwrote {len(out)} questions over {len({q['scan'] for q in out})} scans to {args.out}")
    print("per type:", dict(kept))
    print("folds:", Counter(q["fold"] for q in out), "(expect all Validation)")
    if missing:
        print(f"{len(missing)} VSI ARKitScenes scenes not in manifest ({sum(missing.values())} questions):",
              list(missing)[:10])


if __name__ == "__main__":
    main()
