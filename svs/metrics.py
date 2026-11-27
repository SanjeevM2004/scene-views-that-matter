"""VSI-Bench style metrics."""
import re

import numpy as np

MRA_THRESHOLDS = np.arange(0.50, 0.951, 0.05)


def mra(pred: float, gt: float) -> float:
    """Mean relative accuracy: mean over theta of 1[|pred-gt|/|gt| < 1-theta]."""
    if pred is None or not np.isfinite(pred) or gt == 0:
        return 0.0
    rel = abs(pred - gt) / abs(gt)
    return float(np.mean(rel < 1 - MRA_THRESHOLDS))


_NUM = re.compile(r"-?\d+(?:\.\d+)?")
_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}


def parse_number(text: str):
    """First number in a free-form answer ('3', '2.5 meters', 'three'); None if absent."""
    m = _NUM.search(text.replace(",", ""))
    if m:
        return float(m.group())
    for tok in re.findall(r"[a-z]+", text.lower()):
        if tok in _WORDS:
            return float(_WORDS[tok])
    return None


def parse_letter(text: str, n_options: int):
    """'B', 'B.', '(B) chair', 'The answer is B' -> 1; None if no valid letter."""
    letters = "ABCDEFGH"[:n_options]
    t = text.strip()
    if t[:1].upper() in letters and (len(t) == 1 or not t[1].isalpha()):
        return letters.index(t[0].upper())
    m = re.search(r"\b([A-H])\b", t)
    if m and m.group(1) in letters:
        return letters.index(m.group(1))
    return None
