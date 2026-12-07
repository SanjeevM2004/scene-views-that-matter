"""ViCA-322K ARKitScenes questions -> our question format, matched to manifest scans (CPU).

  python scripts/svs_vica.py --vica-dir data/vica_arkit --manifest data/arkit_manifest.jsonl \
      --out data/svs/vica_questions.jsonl

Input: the 5 VSI-style files of nkkbr/ViCA-322K arkitscenes/base/ (object_count, object_size_estimation,
object_abs_distance, object_relative_distance, room_size). obj_appearance_order and
triangular_positional_relationship are skipped (not in our eval / need video order).

ViCA numeric questions have no options, so options are generated like in svs/qa.py (correct value +
3 distractors) for the teacher; answer_value keeps the true number for open-ended MRA evaluation.
Scenes are split train/val by scan (val_frac); test = VSI-Bench, never ViCA.
Duplicate (scan, question text) pairs are dropped.
"""
import argparse
import json
import re
import sys
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from svs.qa import _numeric_options  # noqa: E402

FILES = {  # ViCA file -> (our type, answer kind)
    "object_count": ("object_counting", "count"),
    "object_size_estimation": ("object_size_estimation", "cm"),
    "object_abs_distance": ("object_abs_distance", "m"),
    "object_relative_distance": ("object_rel_distance", "mc"),
    "room_size": ("room_size_estimation", "m"),
}
OPT = re.compile(r"^\s*([A-H])\.\s*(.+?)\s*$")


def parse_mc(text: str):
    """'Q?\nA. x\nB. y\nPlease provide ...' -> (question, [x, y])."""
    q, opts = [], []
    for line in text.split("\n"):
        m = OPT.match(line)
        if m:
            opts.append(m.group(2))
        elif not line.startswith("Please provide") and not opts:
            q.append(line)
    return " ".join(q).strip(), opts


def convert_record(rec, vica_type, kind, rng, open_numeric=False):
    """-> dict with question/options/answer_idx/answer_value, or None if unusable."""
    human = rec["conversations"][0]["value"].replace("<image>", "").strip()
    gt = rec["conversations"][1]["value"].strip()
    if kind == "mc":
        question, opts = parse_mc(human)
        letter = gt.split(".")[0].strip()
        if len(opts) < 2 or letter not in "ABCDEFGH"[: len(opts)] or len(set(opts)) != len(opts):
            return None
        return {"question": question, "options": opts, "answer_idx": "ABCDEFGH".index(letter), "answer_value": None}
    try:
        v = float(gt)
    except ValueError:
        return None
    if open_numeric:
        return {"question": human, "options": [], "answer_idx": None, "answer_value": v}
    if kind == "count":
        v = int(round(v))
    elif kind == "m":
        v = round(v, 1)
    if v <= 0:
        return None
    opts, ans = _numeric_options(rng, v if kind == "count" else float(v), kind)
    if opts is None:
        return None
    return {"question": human, "options": opts, "answer_idx": ans, "answer_value": float(v)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vica-dir", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=Path("data/arkit_manifest.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("data/svs/vica_questions.jsonl"))
    ap.add_argument("--open-numeric", action="store_true", help="preserve raw numeric labels and omit generated options")
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--per-scene-type", type=int, default=2, help="keep at most N distinct questions per scene and type")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    scan_of = {}
    for i, l in enumerate(args.manifest.read_text().splitlines()):
        if l.strip():
            r = json.loads(l)
            scan_of[r["video_id"]] = (i, r["fold"])
    train_scans = sorted(i for i, f in scan_of.values() if f == "Training")
    rng0 = np.random.default_rng(args.seed)
    val = set(rng0.choice(train_scans, int(round(args.val_frac * len(train_scans))), replace=False).tolist())

    args.out.parent.mkdir(parents=True, exist_ok=True)
    kept, seen, dropped = Counter(), set(), Counter()
    per = Counter()
    with open(args.out, "w") as f:
        for vica_type, (our_type, kind) in FILES.items():
            for n, rec in enumerate(json.loads((args.vica_dir / f"{vica_type}.json").read_text())):
                vid = Path(rec["video"]).stem
                if vid not in scan_of:
                    dropped["scan not in manifest"] += 1
                    continue
                scan, fold = scan_of[vid]
                if fold != "Training":
                    dropped["not a Training-fold scan"] += 1
                    continue
                key = (scan, rec["conversations"][0]["value"])
                if key in seen:
                    dropped["duplicate"] += 1
                    continue
                seen.add(key)
                if args.per_scene_type > 0 and per[(scan, our_type)] >= args.per_scene_type:
                    dropped["per-scene cap"] += 1
                    continue
                qid = f"vica_{our_type}_{vid}_{n}"
                c = convert_record(rec, vica_type, kind, np.random.default_rng([args.seed, zlib.crc32(qid.encode())]),
                                   open_numeric=args.open_numeric)
                if c is None:
                    dropped["unparsable"] += 1
                    continue
                per[(scan, our_type)] += 1
                row = {"qid": qid, "scan": scan, "video_id": vid, "split": "val" if scan in val else "train",
                       "type": our_type, "objects": [], **c}
                f.write(json.dumps(row) + "\n")
                kept[(row["split"], our_type)] += 1
    print("kept:", {f"{s}/{t}": n for (s, t), n in sorted(kept.items())})
    print("dropped:", dict(dropped))
    print(f"wrote {sum(kept.values())} questions to {args.out}")


if __name__ == "__main__":
    main()
