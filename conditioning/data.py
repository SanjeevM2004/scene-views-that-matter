"""Prepare the paired study using the existing ARKitScenes manifest and SigLIP cache."""

import argparse
import hashlib
import json
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from svs.data import SiglipStore, read_jsonl
from svs.select import fps, mmr, topk, uniform_time

TASKS = (
    "object_counting",
    "object_size_estimation",
    "object_abs_distance",
    "room_size_estimation",
    "object_rel_distance",
)
UNITS = ("count", "cm", "m", "m2", "choice")
SELECTORS = ("fps", "mmr")
KS = (2, 4, 8)
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)


def write_json(path, data):
    content = json.dumps(data, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", dir=Path(path).parent, delete=False) as file:
        temp = Path(file.name)
        file.write(content)
    temp.replace(path)


def write_rows(path, rows):
    with Path(path).open("w") as f:
        f.writelines(json.dumps(row, allow_nan=False) + "\n" for row in rows)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def opt_id(text):
    return "option_" + hashlib.sha256(text.encode()).hexdigest()


def room_id(m):
    for key in ("location_id", "room_id", "visit_id"):
        value = str(m.get(key, "")).strip()
        if value.lower() not in {"", "na", "n/a", "none", "nan", "null"}:
            return "room:" + value
    return "scan:" + str(m["video_id"])


def unit_ok(q, task):
    unit = q.get("unit")
    if unit and unit != UNITS[task]:
        return False
    # Several templates only declare the unit inside the question.
    text = q["question"].lower().replace("²", "2")
    if re.search(r"\b(inches|feet|yards|millimeters|millimetres)\b", text):
        return False
    if re.search(r"\b(square met(?:er|re)s?|met(?:er|re)s? squared|m\^?2|sqm)\b", text):
        return task == 3
    if re.search(r"\b(cm|centimet(?:er|re)s?)\b", text):
        return task == 1
    if re.search(r"\b(m|met(?:er|re)s?)\b", text):
        return task == 2
    return True


def prepare(args):
    manifest = read_jsonl(args.manifest)
    rows, exclusions, seen_ids, seen_text = [], [], set(), set()
    source_rooms = defaultdict(set)
    for source, path, fold in (("vica", args.vica, "Training"), ("vsi", args.vsi, "Validation")):
        for q in read_jsonl(path):
            entry = {"source": source, "qid": q["qid"]}
            if q["qid"] in seen_ids:
                raise ValueError(f"duplicate question identifier: {q['qid']}")
            seen_ids.add(q["qid"])
            if q["type"] not in TASKS:
                exclusions.append({**entry, "reason": "out of scope"})
                continue
            scan = q["scan"]
            if not 0 <= scan < len(manifest):
                raise ValueError(f"invalid manifest index: {scan}")
            m = manifest[scan]
            if str(m["video_id"]) != str(q["video_id"]) or m["fold"] != fold:
                raise ValueError(f"source, fold or manifest index mismatch: {q['qid']}")
            source_rooms[source].add(room_id(m))
            frames = m["frames"]
            poses = np.asarray(m["poses"])
            if (
                len(frames) != 32
                or len(set(frames)) != 32
                or poses.shape != (32, 4, 4)
                or not np.isfinite(poses).all()
            ):
                exclusions.append({**entry, "reason": "invalid view pool"})
                continue
            task = TASKS.index(q["type"])
            if not unit_ok(q, task):
                exclusions.append({**entry, "reason": "inconsistent unit"})
                continue
            target = q["answer_idx"] if task == 4 else q["answer_value"]
            options = q.get("options", []) if task == 4 else []
            if task == 4:
                if (
                    not isinstance(target, int)
                    or not 0 <= target < len(options)
                    or len(set(options)) != len(options)
                    or len(options) < 2
                ):
                    exclusions.append({**entry, "reason": "invalid choices"})
                    continue
            elif (
                target is None
                or not np.isfinite(target)
                or target <= 0
                or (task == 0 and int(target) != target)
            ):
                exclusions.append({**entry, "reason": "invalid numeric target"})
                continue
            key = (room_id(m), " ".join(q["question"].casefold().split()), tuple(options))
            if key in seen_text:
                exclusions.append({**entry, "reason": "duplicate question in location"})
                continue
            seen_text.add(key)
            rows.append(
                {
                    "qid": q["qid"],
                    "scan": scan,
                    "video_id": str(m["video_id"]),
                    "room": room_id(m),
                    "source": source,
                    "task": task,
                    "type": TASKS[task],
                    "unit": UNITS[task],
                    "target": target,
                    "options": options,
                    "question": q["question"],
                }
            )
    train_rooms = sorted({q["room"] for q in rows if q["source"] == "vica"})
    if source_rooms["vsi"] & source_rooms["vica"]:
        raise ValueError("physical location occurs in both ViCA training and VSI test")
    rooms = np.random.default_rng(args.split_seed).permutation(train_rooms)
    nval = max(2, round(0.1 * len(rooms)))
    selection = set(rooms[:nval:2])
    confirm = set(rooms[1:nval:2])
    for q in rows:
        q["split"] = (
            "test"
            if q["source"] == "vsi"
            else "selection"
            if q["room"] in selection
            else "confirm"
            if q["room"] in confirm
            else "train"
        )
    counts = {}
    for split in ("train", "selection", "confirm", "test"):
        counts[split] = {}
        for t in TASKS:
            group = [q for q in rows if q["split"] == split and q["type"] == t]
            if not group:
                raise ValueError(f"no questions in {split}/{t}, check data or split seed")
            counts[split][t] = {
                "questions": len(group),
                "scans": len({q["scan"] for q in group}),
                "rooms": len({q["room"] for q in group}),
            }
    args.out.mkdir(parents=True, exist_ok=True)
    write_rows(args.out / "questions.jsonl", rows)
    options = sorted({opt for q in rows for opt in q["options"]})
    write_rows(
        args.out / "texts.jsonl",
        [{"qid": q["qid"], "question": q["question"]} for q in rows]
        + [{"qid": opt_id(s), "question": s} for s in options],
    )
    write_rows(args.out / "excluded.jsonl", exclusions)
    write_json(
        args.out / "audit.json",
        {
            "counts": counts,
            "split_seed": args.split_seed,
            "exclusions": dict(Counter(q["reason"] for q in exclusions)),
            "revisions": args.revisions,
            "sha256": {name: digest(getattr(args, name)) for name in ("manifest", "vica", "vsi")},
            "assignments_sha256": digest(args.out / "questions.jsonl"),
        },
    )


class StudyData:
    def __init__(self, data, manifest, features):
        audit = json.loads((data / "audit.json").read_text())
        if (
            digest(manifest) != audit["sha256"]["manifest"]
            or digest(data / "questions.jsonl") != audit["assignments_sha256"]
        ):
            raise ValueError("manifest or prepared questions changed since preparation")
        self.rows = read_jsonl(data / "questions.jsonl")
        self.manifest = read_jsonl(manifest)
        self.store = SiglipStore(features)
        img, grid, txt = self.store.img, self.store.grid, self.store.txt
        if (
            img.ndim != 3
            or img.shape[:2] != (len(self.manifest), 32)
            or grid is None
            or grid.shape != (*img.shape[:2], 4, img.shape[2])
            or txt.ndim != 2
            or txt.shape != (len(self.store.qrow), img.shape[2])
        ):
            raise ValueError("incompatible SigLIP cache shapes or duplicate text IDs")
        self.rankings = {}
        self.dim = img.shape[-1]
        self.poses, self.times = {}, {}
        for s in {q["scan"] for q in self.rows}:
            m = self.manifest[s]
            self.poses[s] = np.array(m["poses"], np.float32)
            self.times[s] = np.array([float(Path(f).stem.rsplit("_", 1)[1]) for f in m["frames"]])
            # Catch zero-filled or corrupted feature-cache slices before training.
            if (
                not np.isfinite(grid[s]).all()
                or not np.isfinite(img[s]).all()
                or np.any(np.linalg.norm(img[s].astype(np.float32), axis=-1) < 0.9)
                or np.any(np.max(np.abs(grid[s]), axis=(1, 2)) == 0)
            ):
                raise ValueError(f"missing/invalid visual features at scan {s}")
        needed = {q["qid"] for q in self.rows} | {opt_id(o) for q in self.rows for o in q["options"]}
        if needed.difference(self.store.qrow) or not np.isfinite(txt).all():
            raise ValueError("missing or invalid text features; extract prepared texts.jsonl")
        self.splits = {
            s: [q for q in self.rows if q["split"] == s]
            for s in ("train", "selection", "confirm", "test")
        }
        logs = [np.log([q["target"] for q in self.splits["train"] if q["task"] == t]) for t in range(4)]
        self.mean = np.array([a.mean() for a in logs])
        self.sd = np.array([max(a.std(), 1e-6) for a in logs])
        self.max_opts = max(len(q["options"]) for q in self.rows)
        self.partner, self.other_scan = {}, {}
        for split, items in self.splits.items():
            groups, scans = defaultdict(list), defaultdict(set)
            for q in items:
                groups[q["room"], q["task"]].append(q)
                scans[q["room"]].add(q["scan"])
            for members in groups.values():
                members.sort(key=lambda q: q["qid"])
                for i, q in enumerate(members):
                    for step in range(1, len(members)):
                        alt = members[(i + step) % len(members)]
                        if alt["question"].strip().casefold() != q["question"].strip().casefold():
                            self.partner[q["qid"]] = alt["qid"]
                            break
            rooms = sorted(scans)
            if len(rooms) > 1:
                for i, room in enumerate(rooms):
                    self.other_scan[split, room] = min(scans[rooms[(i + 1) % len(rooms)]])

    def ranking(self, scan, qid, selector):
        key = scan, qid, selector
        if key in self.rankings:
            return self.rankings[key]
        img = self.store.img[scan].astype(np.float32)
        rel = img @ self.store.text(qid).astype(np.float32)
        if selector == "mmr":
            ranking = mmr(rel, img, 32, lam=0.7)
        elif selector == "topk":
            ranking = topk(rel, 32)
        else:
            raise ValueError(selector)
        self.rankings[key] = ranking
        return ranking

    def views(self, scan, qid, selector, k):
        if selector == "fps":
            indices = fps(32, k)
        elif selector == "uniform":
            indices = uniform_time(self.times[scan], k)
        else:
            indices = self.ranking(scan, qid, selector)[:k]
        return sorted(indices)

    def batch(self, rows, selectors, ks, alphas, device, control="true"):
        n, kmax = len(rows), max(ks)
        grid = np.zeros((n, kmax, 4, self.dim), np.float32)
        pose = np.zeros((n, kmax, 9), np.float32)
        options = np.zeros((n, self.max_opts, self.dim), np.float32)
        opts_valid = np.zeros(options.shape[:2], bool)
        texts, guided, ids, scans, selection_qids, guide_qids = [], [], [], [], [], []
        for i, (q, sel, k) in enumerate(zip(rows, selectors, ks)):
            qid, scan = q["qid"], q["scan"]
            sq = self.partner[qid] if control == "wrong_selector" else qid
            gq = self.partner[qid] if control == "wrong_guidance" else qid
            if control == "wrong_room":
                scan = self.other_scan[q["split"], q["room"]]
            views = self.views(scan, sq, sel, k)
            ids.append(views)
            scans.append(scan)
            selection_qids.append(sq)
            guide_qids.append(gq)
            grid[i, :k] = self.store.grid[scan, views]
            cameras = self.poses[scan][views]
            reference = cameras[0]
            rot = reference[:3, :3].T @ cameras[:, :3, :3]
            trans = (cameras[:, :3, 3] - reference[:3, 3]) @ reference[:3, :3]
            pose[i, :k] = np.concatenate((trans, rot[:, :, 0], rot[:, :, 1]), axis=-1)
            texts.append(self.store.text(qid))
            guided.append(self.store.text(gq))
            for j, opt in enumerate(q["options"]):
                options[i, j] = self.store.text(opt_id(opt))
                opts_valid[i, j] = True
        tasks = np.array([q["task"] for q in rows])
        target = np.array([q["target"] for q in rows], dtype=np.float32)
        numeric = tasks < 4
        target[numeric] = (np.log(target[numeric]) - self.mean[tasks[numeric]]) / self.sd[tasks[numeric]]
        arrays = {
            "grid": grid,
            "pose": pose,
            "text": np.array(texts, np.float32),
            "guide": np.array(guided, np.float32),
            "ks": np.array(ks),
            "alpha": np.array(alphas, np.float32),
            "opts": options,
            "valid": opts_valid,
            "task": tasks,
            "target": target,
        }
        return {k: torch.as_tensor(v, device=device) for k, v in arrays.items()}, (
            ids,
            scans,
            selection_qids,
            guide_qids,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "vica", "vsi", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--revisions", required=True, help="actual ViCA/VSI revisions and ARKitScenes release"
    )
    p.add_argument("--split-seed", type=int, default=0)
    prepare(p.parse_args())
