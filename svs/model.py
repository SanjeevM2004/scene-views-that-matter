"""Student selectors and the teacher datamodel.

SetValueNet(mode="set"):   f(question, S) -> predicted teacher log p(correct | views S).
    Tokens: [CLS, question, 32 candidate views]; each view token carries a learned
    in-S / not-in-S embedding, so the model sees what the subset covers and what it misses.
SetValueNet(mode="point"): per-view score (ablation, like per-view selectors): same
    encoder, no membership, regressed on the teacher datamodel weights.
"""
import numpy as np
import torch
from torch import nn

from mvfp.poses import normalize_poses, pose_to_vec


def fit_datamodel(subsets, y, n_views=32, lam=1.0):
    """Ridge fit y_m ~ b + sum_i w_i [i in S_m]. Intercept unpenalised. -> (b, w[n_views])."""
    X = np.zeros((len(subsets), n_views))
    for m, s in enumerate(subsets):
        X[m, list(s)] = 1.0
    y = np.asarray(y, dtype=np.float64)
    xm, ym = X.mean(0), y.mean()
    Xc = X - xm
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(n_views), Xc.T @ (y - ym))
    return float(ym - xm @ w), w


def pose_codes(poses: torch.Tensor) -> torch.Tensor:
    """[B, V, 4, 4] -> [B, V, 9] in a frame built from all V candidate cameras."""
    return pose_to_vec(normalize_poses(poses))


class SetValueNet(nn.Module):
    def __init__(self, d_img, d_txt, d=256, layers=4, heads=8, n_grid=4, mode="set", dropout=0.1):
        super().__init__()
        assert mode in ("set", "point")
        self.mode, self.n_grid = mode, n_grid
        self.img = nn.Sequential(nn.LayerNorm(d_img), nn.Linear(d_img, d))
        self.grid = nn.Sequential(nn.LayerNorm(d_img * n_grid), nn.Linear(d_img * n_grid, d)) if n_grid else None
        self.pose = nn.Sequential(nn.Linear(9, d), nn.GELU(), nn.Linear(d, d))
        self.txt = nn.Sequential(nn.LayerNorm(d_txt), nn.Linear(d_txt, d))
        self.inter = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
        self.member = nn.Embedding(2, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.tok_type = nn.Parameter(torch.zeros(3, d))                 # cls / question / view
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)
        nn.init.normal_(self.cls, std=0.02)
        nn.init.normal_(self.tok_type, std=0.02)

    def encode_views(self, img, grid, pose):
        """img [B,V,Di], grid [B,V,G,Di] or None, pose [B,V,9] -> [B,V,d] (membership-free part)."""
        v = self.img(img) + self.pose(pose)
        if self.grid is not None and grid is not None:
            v = v + self.grid(grid.flatten(2))
        return v + self.tok_type[2]

    def forward(self, views, txt, member=None):
        """views [B,V,d] from encode_views (may be expanded over subsets), txt [B,Dt],
        member [B,V] bool (mode=set). -> value [B] (set) or scores [B,V] (point)."""
        B, V, _ = views.shape
        if self.mode == "set":
            views = views + self.member(member.long())
        q = self.txt(txt).unsqueeze(1)
        views = views + self.inter(q * views)                 # explicit question x view interaction
        x = torch.cat([self.cls.expand(B, -1, -1) + self.tok_type[0], q + self.tok_type[1], views], 1)
        h = self.norm(self.enc(x))
        if self.mode == "set":
            return self.head(h[:, 0]).squeeze(-1)
        return self.head(h[:, 2:]).squeeze(-1)


@torch.no_grad()
def greedy_select(net, views, txt, k_max, delta=None):
    """Greedy forward selection with a set model for ONE question.
    views [1,V,d], txt [1,Dt]. Returns (order[list], values[list] after each step, full_value).
    If delta is given, stops once f(S) >= f(all) - delta (adaptive K)."""
    V = views.shape[1]
    full = float(net(views, txt, torch.ones(1, V, dtype=torch.bool, device=views.device)))
    chosen, vals = [], []
    cur = torch.zeros(V, dtype=torch.bool, device=views.device)
    for _ in range(min(k_max, V)):
        cand = [i for i in range(V) if not cur[i]]
        m = cur.repeat(len(cand), 1)
        m[torch.arange(len(cand)), torch.tensor(cand)] = True
        f = net(views.expand(len(cand), -1, -1), txt.expand(len(cand), -1), m)
        j = int(torch.argmax(f))
        chosen.append(cand[j])
        vals.append(float(f[j]))
        cur[cand[j]] = True
        if delta is not None and vals[-1] >= full - delta:
            break
    return chosen, vals, full
