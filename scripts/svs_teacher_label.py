"""Teacher labels: VLM log p(correct option) on random view subsets of each question.

Every question is scored as multiple choice (templated numeric questions carry options).
Output: one jsonl per shard in --out, a line per question:
  {qid, subsets: [[views]...], logp: [...], full_logp, sizes}
Resumable: questions already in the shard file are skipped (Slurm --requeue safe).

  python scripts/svs_teacher_label.py --questions data/svs/questions.jsonl --splits train val \
      --pack-dir $BASE/arkit_packed --out data/svs/teacher --limit 12000 --shard 0 --n-shards 1
"""
import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from svs.data import load_questions, prompt  # noqa: E402

SIZES = (1, 2, 3, 4, 6, 8, 12)


def sample_subsets(rng, n_views, m, sizes=SIZES):
    out = []
    for j in range(m):
        k = sizes[j % len(sizes)] if j < len(sizes) else int(rng.choice(sizes))
        out.append(sorted(int(i) for i in rng.permutation(n_views)[:k]))
    return out


def label_questions(vlm, qs, n_views, m, batch_size, out_path, seed=0, log_every=50):
    done = set()
    if out_path.exists():
        done = {json.loads(l)["qid"] for l in out_path.read_text().splitlines() if l.strip()}
    todo = [q for q in qs if q["qid"] not in done and q.get("options")]
    print(f"{len(done)} done, {len(todo)} to label -> {out_path}", flush=True)
    t0, n_fwd = time.time(), 0
    with open(out_path, "a") as f:
        for qi, q in enumerate(todo):
            rng = np.random.default_rng([seed, zlib.crc32(q["qid"].encode())])
            subsets = sample_subsets(rng, n_views, m) + [list(range(n_views))]
            p = prompt(q, open_ended=False)
            items = [{"qid": q["qid"], "scan": q["scan"], "views": s, "prompt": p,
                      "n_options": len(q["options"]), "answer_idx": q["answer_idx"]} for s in subsets]
            items_sorted = sorted(range(len(items)), key=lambda i: len(items[i]["views"]))
            logp = [None] * len(items)
            # batch by similar size; the 32-view item goes alone-ish at the end
            for b in range(0, len(items_sorted), batch_size):
                idx = items_sorted[b: b + batch_size]
                lps = vlm.option_logprobs([items[i] for i in idx])
                for i, lp in zip(idx, lps):
                    logp[i] = float(lp[q["answer_idx"]])
            n_fwd += len(items)
            f.write(json.dumps({"qid": q["qid"], "subsets": subsets[:-1], "logp": logp[:-1],
                                "full_logp": logp[-1], "type": q["type"]}) + "\n")
            f.flush()
            if qi % log_every == 0:
                el = time.time() - t0
                print(f"  {qi}/{len(todo)}  {n_fwd / max(el, 1e-6):.1f} fwd/s  eta {(len(todo) - qi) * el / max(qi, 1) / 3600:.2f} h",
                      flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", nargs="+", default=["data/svs/questions.jsonl"])
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--out", type=Path, default=Path("data/svs/teacher"))
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--upscale", type=float, default=1.0)
    ap.add_argument("--m", type=int, default=24, help="random subsets per question (+ the full set)")
    ap.add_argument("--n-views", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="random subsample of questions (seeded)")
    ap.add_argument("--types", nargs="*", default=None, help="only these question types")
    ap.add_argument("--per-type", type=int, default=0, help="at most N questions per type (seeded), after --types")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    qs = load_questions(args.questions, splits=args.splits, types=args.types, limit=args.limit, seed=args.seed)
    if args.per_type:
        rng, by_t = np.random.default_rng(args.seed), {}
        for q in qs:
            by_t.setdefault(q["type"], []).append(q)
        keep = {q["qid"] for v in by_t.values() for q in (v if len(v) <= args.per_type else
                [v[i] for i in rng.choice(len(v), args.per_type, replace=False)])}
        qs = [q for q in qs if q["qid"] in keep]
    print(f"{len(qs)} questions: " + ", ".join(f"{t} {sum(q['type'] == t for q in qs)}" for t in sorted({q['type'] for q in qs})), flush=True)
    qs = qs[args.shard:: args.n_shards]
    from svs.vlm import PackedViews, QwenVL
    vlm = QwenVL(PackedViews(args.pack_dir, args.upscale), name=args.model)
    args.out.mkdir(parents=True, exist_ok=True)
    label_questions(vlm, qs, args.n_views, args.m, args.batch_size,
                    args.out / f"shard{args.shard:02d}of{args.n_shards:02d}.jsonl", seed=args.seed)


if __name__ == "__main__":
    main()
