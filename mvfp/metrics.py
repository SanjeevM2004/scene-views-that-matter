"""Multi-label metrics, including the seen/unseen split."""
import numpy as np
from sklearn.metrics import average_precision_score


def macro_ap(scores: np.ndarray, labels: np.ndarray, min_pos: int = 5, classes=None):
    """Mean AP over classes with >= min_pos positives and at least one negative."""
    per_class = {}
    for c in range(labels.shape[1]):
        y = labels[:, c]
        if y.sum() >= min_pos and (1 - y).sum() > 0:
            name = classes[c] if classes else str(c)
            per_class[name] = float(average_precision_score(y, scores[:, c]))
    mean = float(np.mean(list(per_class.values()))) if per_class else float("nan")
    return mean, per_class


def seen_unseen_ap(scores, labels, seen, min_pos: int = 5):
    """AP where positives are restricted to (present & seen in context) or
    (present & not seen in context); negatives are all absent cases.

    seen: [N, C] bool, class visible in at least one context view.
    """
    out = {}
    for name, mask in [("seen", seen), ("unseen", ~seen)]:
        aps = []
        for c in range(labels.shape[1]):
            pos = (labels[:, c] > 0) & mask[:, c]
            neg = labels[:, c] == 0
            if pos.sum() >= min_pos and neg.sum() > 0:
                keep = pos | neg
                aps.append(average_precision_score(pos[keep].astype(int), scores[keep, c]))
        out[name] = float(np.mean(aps)) if aps else float("nan")
        out[f"{name}_n_classes"] = len(aps)
        out[f"{name}_n_pos"] = int(((labels > 0) & mask).sum())
    return out
