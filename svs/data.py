"""Loading questions, scan metadata, SigLIP features and teacher labels."""
import json
from pathlib import Path

import numpy as np

from svs.qa import NUMERIC_TYPES, render_mc, render_open

PREAMBLE = "These are images of one indoor room, taken from different viewpoints.\n"


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def load_questions(paths, splits=None, types=None, limit=0, seed=0):
    qs = [q for p in paths for q in read_jsonl(p)]
    if splits:
        qs = [q for q in qs if q["split"] in splits]
    if types:
        qs = [q for q in qs if q["type"] in types]
    if limit and len(qs) > limit:
        idx = np.random.default_rng(seed).permutation(len(qs))[:limit]
        qs = [qs[i] for i in sorted(idx)]
    return qs


def is_open(q):
    """Numeric types are evaluated open-ended (generate + MRA) as in VSI-Bench; the rest are
    multiple choice (letter scoring + accuracy). Templated numeric questions also have
    options, which only the teacher uses."""
    return q.get("answer_value") is not None and q["type"] in NUMERIC_TYPES


def prompt(q, open_ended):
    return PREAMBLE + (render_open(q["question"]) if open_ended else render_mc(q["question"], q["options"]))


def frame_times(manifest_path):
    """scan index -> capture timestamps of its candidate views (from frame file names)."""
    out = []
    for r in read_jsonl(manifest_path):
        out.append(np.array([float(Path(f).stem[len(r["video_id"]) + 1:]) for f in r["frames"]]))
    return out


def manifest_poses(manifest_path):
    return [np.array(r["poses"], dtype=np.float32) for r in read_jsonl(manifest_path)]


def load_scenes(path):
    return {s["scan"]: s for s in read_jsonl(path)} if path and Path(path).exists() else {}


class SiglipStore:
    """img.npy [N,V,D] pooled (L2-normalised), grid.npy [N,V,4,D], txt.npy [Q,D] + txt_qids.json."""

    def __init__(self, root):
        root = Path(root)
        self.img = np.load(root / "img.npy", mmap_mode="r")
        self.grid = np.load(root / "grid.npy", mmap_mode="r") if (root / "grid.npy").exists() else None
        self.txt = np.load(root / "txt.npy")
        self.qrow = {q: i for i, q in enumerate(json.loads((root / "txt_qids.json").read_text()))}

    def text(self, qid):
        return self.txt[self.qrow[qid]]


def load_teacher(paths):
    """qid -> {"subsets": [[views]], "logp": [...], "full_logp": float}."""
    out = {}
    for p in paths:
        for f in sorted(Path(p).glob("*.jsonl")) if Path(p).is_dir() else [Path(p)]:
            for r in read_jsonl(f):
                out[r["qid"]] = r
    return out
