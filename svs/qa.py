"""VSI-Bench-style templated questions from ARKitScenes 3D boxes (world frame, +z up, metres).

Every question is stored as multiple choice (the teacher scores option letters).
Numeric types (counting, size, abs distance) also keep `answer_value`, so they can be
evaluated open-ended with MRA like VSI-Bench.
"""
from dataclasses import dataclass

import numpy as np

LETTERS = "ABCDEFGH"
NUMERIC_TYPES = ("object_counting", "object_size_estimation", "object_abs_distance", "room_size_estimation")
TYPES = ("object_counting", "object_size_estimation", "object_abs_distance", "object_rel_distance",
         "object_rel_direction_easy", "object_rel_direction_medium", "object_rel_direction_hard")


@dataclass
class Obj:
    label: str
    corners: np.ndarray          # [8, 3], order from prep_arkitscenes.read_boxes

    @property
    def centroid(self):
        return self.corners.mean(0)

    @property
    def extents(self):
        c = self.corners
        return np.array([np.linalg.norm(c[4] - c[0]), np.linalg.norm(c[2] - c[0]), np.linalg.norm(c[1] - c[0])])

    def points(self, n=5):
        """n^3 points filling the box (for closest-point distances)."""
        c = self.corners
        a = np.linspace(0, 1, n)
        g = np.stack(np.meshgrid(a, a, a, indexing="ij"), -1).reshape(-1, 3)
        return c[0] + g[:, :1] * (c[4] - c[0]) + g[:, 1:2] * (c[2] - c[0]) + g[:, 2:] * (c[1] - c[0])


def nice(label: str) -> str:
    return {"tv_monitor": "tv"}.get(label, label.replace("_", " "))


def closest_distance(a: Obj, b: Obj) -> float:
    pa, pb = a.points(), b.points()
    return float(np.sqrt(((pa[:, None] - pb[None]) ** 2).sum(-1)).min())


def direction(stand: Obj, face: Obj, query: Obj):
    """Signed angle (deg, CCW positive = to the left) of `query` relative to the facing direction,
    on the ground plane."""
    f = (face.centroid - stand.centroid)[:2]
    v = (query.centroid - stand.centroid)[:2]
    return float(np.degrees(np.arctan2(f[0] * v[1] - f[1] * v[0], f @ v))), np.linalg.norm(f), np.linalg.norm(v)


def render_mc(question: str, options) -> str:
    opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(options))
    return f"{question}\nOptions:\n{opts}\nAnswer with the option's letter from the given choices directly."


def render_open(question: str) -> str:
    return f"{question}\nPlease answer the question using a single word or phrase."


def _numeric_options(rng, value, kind):
    """Correct value + 3 distractors, shuffled. Returns (options[str], answer_idx)."""
    if kind == "count":
        pool = [v for v in range(max(0, value - 3), value + 5) if v != value]
        vals = [value] + list(rng.choice(pool, 3, replace=False))
        fmt = lambda v: str(int(v))  # noqa: E731
    else:
        ratios = rng.choice([0.4, 0.55, 0.7, 1.4, 1.8, 2.5], 3, replace=False)
        if kind == "cm":
            vals = [int(round(value))] + [int(round(value * r)) for r in ratios]
            fmt = lambda v: str(int(v))  # noqa: E731
        else:
            vals = [round(value, 1)] + [round(max(0.1, value * r), 1) for r in ratios]
            fmt = lambda v: f"{v:.1f}"  # noqa: E731
    if len(set(vals)) < 4:
        return None, None
    order = rng.permutation(4)
    opts = [fmt(vals[i]) for i in order]
    return opts, int(np.where(order == 0)[0][0])


def make_questions(objs, rng, per_type=3):
    """objs: list[Obj] of one scan -> list of question dicts (without scan ids).
    Each dict: type, question, options, answer_idx, answer_value, objects (indices into objs)."""
    out = []
    labels = [o.label for o in objs]
    counts = {l: labels.count(l) for l in set(labels)}
    unique = [i for i, o in enumerate(objs) if counts[o.label] == 1]

    def add(t, q, opts, ans, value, used):
        if opts is not None:
            out.append({"type": t, "question": q, "options": opts, "answer_idx": ans,
                        "answer_value": value, "objects": [int(i) for i in used]})

    # counting: favour categories with >1 instance (single instances are trivial if seen)
    cats = sorted(counts, key=lambda l: (counts[l] == 1, rng.random()))
    for l in cats[:per_type]:
        if counts[l] == 1 and rng.random() > 0.3:
            continue
        opts, ans = _numeric_options(rng, counts[l], "count")
        add("object_counting", f"How many {nice(l)}(s) are in this room?", opts, ans, float(counts[l]),
            [i for i, x in enumerate(labels) if x == l])

    for i in rng.permutation(unique)[:per_type]:
        v = float(objs[i].extents.max() * 100)
        opts, ans = _numeric_options(rng, v, "cm")
        add("object_size_estimation", f"What is the length of the longest dimension (length, width, or height) "
            f"of the {nice(objs[i].label)}, measured in centimeters?", opts, ans, round(v), [i])

    if len(unique) >= 2:
        pairs = [(a, b) for a in unique for b in unique if a < b]
        for k in rng.permutation(len(pairs))[:per_type]:
            a, b = pairs[k]
            d = closest_distance(objs[a], objs[b])
            if d < 0.2:
                continue
            opts, ans = _numeric_options(rng, d, "m")
            add("object_abs_distance", f"Measuring from the closest point of each object, what is the "
                f"distance between the {nice(objs[a].label)} and the {nice(objs[b].label)} (in meters)?",
                opts, ans, round(d, 1), [a, b])

    if len(unique) >= 4:
        for x in rng.permutation(unique)[:per_type]:
            others = [int(i) for i in rng.permutation([u for u in unique if u != x])[:4]]
            d = np.array([closest_distance(objs[x], objs[o]) for o in others])
            s = np.sort(d)
            if s[1] < 1.15 * s[0] + 0.1:            # ambiguous nearest object
                continue
            opts = [nice(objs[o].label) for o in others]
            add("object_rel_distance", f"Measuring from the closest point of each object, which of these objects "
                f"({', '.join(opts)}) is the closest to the {nice(objs[x].label)}?", opts, int(np.argmin(d)),
                None, [x] + others)

    if len(unique) >= 3:
        n_easy = n_med = n_hard = 0
        for _ in range(16 * per_type):
            if min(n_easy, n_med, n_hard) >= per_type:
                break
            s, f, q = (int(i) for i in rng.choice(unique, 3, replace=False))
            ang, lf, lv = direction(objs[s], objs[f], objs[q])
            if lf < 0.3 or lv < 0.3:
                continue
            S, F, Q = (nice(objs[i].label) for i in (s, f, q))
            base = f"If I am standing by the {S} and facing the {F}, is the {Q} to my"
            # wording follows VSI-Bench (checked against its ARKitScenes questions)
            if n_easy < per_type and 15 < abs(ang) < 165:
                opts = ["left", "right"]
                add("object_rel_direction_easy", f"If I am standing by the {S} and facing the {F}, is the {Q} to the "
                    f"left or the right of the {F}?", opts, 0 if ang > 0 else 1, None, [s, f, q])
                n_easy += 1
            elif n_med < per_type and abs(ang) > 15 and abs(abs(ang) - 135) > 10:
                opts = ["left", "right", "back"]
                ans = 2 if abs(ang) >= 135 else (0 if ang > 0 else 1)
                add("object_rel_direction_medium", f"{base} left, right, or back?\nAn object is to my back if I would "
                    "have to turn at least 135 degrees in order to face it.", opts, ans, None, [s, f, q])
                n_med += 1
            elif n_hard < per_type and min(abs(ang) % 90, 90 - abs(ang) % 90) > 15:
                opts = ["front-left", "front-right", "back-left", "back-right"]
                ans = (0 if abs(ang) < 90 else 2) + (0 if ang > 0 else 1)
                add("object_rel_direction_hard", f"{base} front-left, front-right, back-left, or back-right? "
                    "The directions refer to the quadrants of a Cartesian plane (if I am standing at the origin "
                    "and facing along the positive y-axis).", opts, ans, None, [s, f, q])
                n_hard += 1
    return out
