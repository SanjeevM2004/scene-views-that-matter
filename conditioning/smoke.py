"""Create small, deterministic stand-ins for both question sources and the SigLIP cache."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from conditioning.data import TASKS, prepare, write_json, write_rows
from svs.data import read_jsonl


def create(root):
    root.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(1)
    manifest, vica, vsi = [], [], []
    for scan in range(26):
        vid = str(scan)
        poses = np.tile(np.eye(4), (32, 1, 1))
        poses[:, :3, 3] = rng.normal(size=(32, 3))
        manifest.append(
            {
                "video_id": vid,
                "fold": "Training" if scan < 22 else "Validation",
                "location_id": vid,
                "rot_k": 0,
                "frames": [f"{vid}_{i}.png" for i in range(32)],
                "poses": poses.tolist(),
            }
        )
        for t, task in enumerate(TASKS):
            for j, obj in enumerate(("chair", "desk")):
                row = {
                    "qid": f"{vid}-{task}-{obj}",
                    "scan": scan,
                    "video_id": vid,
                    "type": task,
                    "question": f"{task} {obj}?",
                    "answer_value": 1 + (scan + j) % 7 if t < 4 else None,
                    "options": ["chair", "table", "bed"] if t == 4 else [],
                    "answer_idx": (scan + j) % 3 if t == 4 else None,
                }
                (vica if scan < 22 else vsi).append(row)
    for name, rows in (("manifest", manifest), ("vica", vica), ("vsi", vsi)):
        write_rows(root / (name + ".jsonl"), rows)
    prepare(
        SimpleNamespace(
            manifest=root / "manifest.jsonl",
            vica=root / "vica.jsonl",
            vsi=root / "vsi.jsonl",
            out=root / "study",
            revisions="synthetic",
            split_seed=0,
        )
    )
    texts = read_jsonl(root / "study/texts.jsonl")
    d = 16
    dest = root / "siglip"
    dest.mkdir()
    for name, shape in (("img", (26, 32, d)), ("grid", (26, 32, 4, d)), ("txt", (len(texts), d))):
        a = rng.normal(size=shape)
        a /= np.linalg.norm(a, axis=-1, keepdims=True)
        np.save(dest / (name + ".npy"), a.astype(np.float16))
    write_json(dest / "txt_qids.json", [r["qid"] for r in texts])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    create(p.parse_args().directory)
