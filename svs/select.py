"""View selection baselines. Each returns an ordered list of K view indices out of V=32.

Candidate views are stored in farthest-point-sampling order (prep_arkitscenes), so
'fps' (first K) is a pure coverage baseline.
"""
import numpy as np


def uniform_time(ts, k):
    """K views evenly spaced in capture time (the usual 'uniform frame sampling')."""
    order = np.argsort(ts)
    pos = ((np.arange(k) + 0.5) * len(ts) / k).astype(int)
    return [int(order[p]) for p in pos]


def fps(n, k):
    return list(range(min(k, n)))


def random_views(n, k, rng):
    return [int(i) for i in rng.permutation(n)[:k]]


def topk(scores, k):
    return [int(i) for i in np.argsort(-np.asarray(scores), kind="stable")[:k]]


def mmr(rel, img, k, lam=0.7):
    """Maximal marginal relevance: lam * relevance - (1-lam) * max cosine to chosen views.
    rel [V] (e.g. SigLIP image-text cosine), img [V,D] L2-normalised."""
    rel = np.asarray(rel, dtype=np.float64)
    rel = (rel - rel.mean()) / (rel.std() + 1e-8)
    sim = img @ img.T
    chosen = [int(np.argmax(rel))]
    while len(chosen) < min(k, len(rel)):
        red = sim[:, chosen].max(1)
        s = lam * rel - (1 - lam) * red * 3.0      # redundancy on a comparable (z-like) scale
        s[chosen] = -np.inf
        chosen.append(int(np.argmax(s)))
    return chosen


def coverage_gt(vis, objects, k):
    """Privileged: greedy max coverage of the question's objects using GT boxes.
    vis [V, n_obj] bool; objects = indices of objects the question mentions.
    Ties: more scene objects covered, then FPS order."""
    vis = np.asarray(vis, dtype=bool)
    V = vis.shape[0]
    if vis.size == 0:
        return fps(V, k)
    q = np.zeros(vis.shape[1], dtype=bool)
    q[list(objects)] = True
    seen_q = np.zeros_like(q)
    seen_all = np.zeros_like(q)
    chosen = []
    for _ in range(min(k, V)):
        gain = (vis & q & ~seen_q).sum(1) * 1000 + (vis & ~seen_all).sum(1) * 10 - np.arange(V) * 1e-3
        gain[chosen] = -np.inf
        j = int(np.argmax(gain))
        chosen.append(j)
        seen_q |= vis[j] & q
        seen_all |= vis[j]
    return chosen
