"""CORE (Paper A, Revision 3): within-video contrastive, self-referenced patch MIL. Shared library.

Pipeline per video (2 fps, causal throughout):
  cells x_t(c), c in 0..63 (8x8 grid of 2x2-pooled DINOv2-S patch tokens, 384-d)  [core_cache.py]
  reference r(c) = mean over frames with t < T_ref (T_ref in {1, 2} s; the video's own first seconds)
  delta d_t(c) = x_t(c) - r(c)
  feature f_t(c) = [d_t(c)/s, ||d_t(c)||/(s*sqrt(384))]  (385-d; s = RMS of d over training frames of the fit)
  cell logit z_t(c) = scorer(f_t(c)),   scorer = linear or 1-hidden-layer MLP (64 ReLU units)
  frame logit g_t = mean of the top-m cell logits (MIL)
  pooled series  P_t = causal mean of g over the last n samples
  persistence    S_t = causal min of P over the last L samples (partial windows allowed for M1/M2 series)
  alarm series   A_t = S_t if t index >= L-1 else -1e9 (no alarm before L full samples)
  alarm at first t with A_t >= theta; theta chosen on training videos by timed F1 (first maximiser).
Training labels (frame level): positives t >= onset -> 1; positives t < onset - 2 -> 0 (within-video
contrastive negatives); positives in [onset - 2, onset) dropped; negatives -> 0 on all frames.
Loss: class-balanced BCE on the frame logit, plus lam * ||W||^2 (weight matrices only), Adam.

Only the 400 training videos are used by CV; the test split is touched only by core_test.py after the gate.
"""
import os
import sys
import json

PA_CODE = "/home/user/SENTINEL-E/mva2027/paperA/code"
if PA_CODE not in sys.path:
    sys.path.insert(0, PA_CODE)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import null_controls as NC  # noqa: E402  (shared protocol metrics; not modified)

CACHE = "/home/user/mva_cache/paperA/core"
RES = "/home/user/SENTINEL-E/mva2027/paperA/results/core"
META = NC.META
TOL = NC.TOL
DIM = 385
LR = 3e-3
EPOCHS = 4
BATCH = 256
HID = 64

# ---- configuration grid (main arm: 2 scorers x 2 T_ref x 2 L2 x 3 m x 2 (n,L) = 48 configs)
SCORERS = ["lin", "mlp"]
TREFS = [1.0, 2.0]
LAMS = [1e-3, 1e-2]
MS = [1, 2, 4]
POST_MAIN = [(1, 1), (3, 3)]          # (n, L) in samples at 2 fps: pooling window and persistence
ARMS = {
    # name: (feature mode, within-video negatives, fit grid keys, post grid)
    "core": dict(mode="delta", within=True, tref=True, m=True, post=POST_MAIN),
    "abl_no_within_negatives": dict(mode="delta", within=False, tref=True, m=True, post=POST_MAIN),
    "abl_raw_patches": dict(mode="raw", within=True, tref=False, m=True, post=POST_MAIN),
    "abl_global_mean": dict(mode="global", within=True, tref=True, m=False, post=POST_MAIN),
    "abl_no_persistence": dict(mode="delta", within=True, tref=True, m=True, post=[(1, 1), (3, 1)]),
}
FILL = -1e9


# ------------------------------------------------------------------ data
def load_all():
    """All 500 videos in metadata order. Returns dict of arrays and lists."""
    raw = json.load(open(META, encoding="utf-8"))["videos"]
    lab = np.array([bool(v["label"]) for v in raw])
    ons = np.array([float(v["onset_s"]) if v["label"] else 0.0 for v in raw])
    dur = np.array([float(v["label_duration_s"]) for v in raw])
    split = np.array([v["split"] for v in raw])
    typ = []
    for v in raw:
        et = v["event_type"] or ""
        typ.append("static" if "static" in et else ("dynamic" if "dynamic" in et else "normal"))
    tod = np.array([v["time_of_day"] or "" for v in raw])
    names = [v["video"] for v in raw]
    cells, times = [], []
    for v in raw:
        z = np.load(os.path.join(CACHE, v["split"], v["video"] + ".npz"))
        cells.append(z["cells"])
        times.append(z["t"].astype(np.float64))
    T = np.array([len(t) for t in times])
    off = np.concatenate([[0], np.cumsum(T)])
    FX = np.concatenate(cells, 0)                      # (N, 64, 384) float16
    FT = np.concatenate(times)
    FV = np.repeat(np.arange(len(raw)), T)             # frame -> video
    refs = {}
    for tref in TREFS:
        R = np.zeros((len(raw), 64, 384), np.float32)
        for v in range(len(raw)):
            m = times[v] < tref
            if not m.any():
                m[0] = True
            R[v] = cells[v][m].astype(np.float32).mean(0)
        refs[tref] = R
    return dict(names=names, split=split, lab=lab, ons=ons, dur=dur, typ=np.array(typ), tod=tod,
                times=times, T=T, off=off, FX=FX, FT=FT, FV=FV, refs=refs, raw=raw)


def tr_idx(D):
    return np.flatnonzero(D["split"] == "train")


def te_idx(D):
    return np.flatnonzero(D["split"] == "test")


# ------------------------------------------------------------------ features and labels
def raw_feats(D, gidx, tref, mode):
    """(B,64,384) deltas (or raw cells) as float32 torch tensor, for global frame indices gidx."""
    X = torch.from_numpy(D["FX"][gidx].astype(np.float32))
    if mode == "raw":
        return X
    R = torch.from_numpy(D["refs"][tref][D["FV"][gidx]])
    return X - R


def to_features(d, s, mode):
    """d: (B,64,384) deltas -> (B,64,385) cell features, or (B,385) for mode 'global'."""
    if mode == "global":
        d = d.mean(1)                                   # (B,384)
        return torch.cat([d / s, d.norm(dim=-1, keepdim=True) / (s * np.sqrt(384.0))], -1)
    n = d.norm(dim=-1, keepdim=True) / (s * np.sqrt(384.0))
    return torch.cat([d / s, n], -1)


def fit_scale(D, fidx, tref, mode, n=2000, seed=0):
    """RMS of the feature deltas over a random sample of the fit's training frames (train videos only)."""
    rng = np.random.default_rng(seed)
    g = rng.choice(fidx, size=min(n, len(fidx)), replace=False)
    d = raw_feats(D, g, tref, mode)
    if mode == "global":
        d = d.mean(1)
    return float(torch.sqrt((d ** 2).mean()).clamp_min(1e-6))


def frame_labels(D, gidx, within):
    """1 = post-onset positive, 0 = negative or (if within) pre-onset positive, -1 = dropped."""
    lab = D["lab"][D["FV"][gidx]]
    ons = D["ons"][D["FV"][gidx]]
    t = D["FT"][gidx]
    y = np.full(len(gidx), -1, np.int64)
    y[~lab] = 0
    y[lab & (t >= ons)] = 1
    pre = lab & (t < ons - TOL)
    y[pre] = 0 if within else -1
    return y


# ------------------------------------------------------------------ scorer
class Scorer(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind == "lin":
            self.net = nn.Linear(DIM, 1)
        else:
            self.net = nn.Sequential(nn.Linear(DIM, HID), nn.ReLU(), nn.Linear(HID, 1))

    def forward(self, f):
        return self.net(f).squeeze(-1)


def frame_logit(z, m):
    """z: (B,64) cell logits -> (B,) top-m mean (MIL). m=None for the global arm (z already per frame)."""
    if m is None:
        return z
    if m == 1:
        return z.max(1).values
    return torch.topk(z, m, dim=1).values.mean(1)


def prepare(D, fidx, tref, mode, seed=0):
    """Features of all frames of the given training videos for one (T_ref, mode); shared by all fits
    with the same fold, T_ref and mode (labels are applied per fit)."""
    g = np.flatnonzero(np.isin(D["FV"], fidx))
    s = fit_scale(D, g, tref, mode, seed=seed)
    F = torch.cat([to_features(raw_feats(D, g[b:b + 2048], tref, mode), s, mode)
                   for b in range(0, len(g), 2048)], 0)
    return dict(g=g, F=F, s=s, tref=tref, mode=mode)


def fit(D, prep, kind, within, lam, m, seed=0):
    """Train one scorer on the prepared frames. Returns (net, s)."""
    torch.manual_seed(seed)
    mode, tref, s = prep["mode"], prep["tref"], prep["s"]
    y = frame_labels(D, prep["g"], within)
    keep = np.flatnonzero(y >= 0)
    y = y[keep]
    npos = max(int((y == 1).sum()), 1)
    nneg = max(int((y == 0).sum()), 1)
    w = np.where(y == 1, 0.5 / npos, 0.5 / nneg).astype(np.float32)
    net = Scorer(kind)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    rng = np.random.default_rng(seed)
    mm = None if mode == "global" else m
    yt = torch.from_numpy(y.astype(np.float32))
    wt = torch.from_numpy(w)
    F = prep["F"]
    for _ in range(EPOCHS):
        perm = rng.permutation(len(keep))
        for b in range(0, len(keep), BATCH):
            sel = perm[b:b + BATCH]
            z = net(F[torch.from_numpy(keep[sel])])
            logit = frame_logit(z, mm)
            bce = nn.functional.binary_cross_entropy_with_logits(logit, yt[sel], reduction="none")
            loss = (wt[sel] * bce).sum() / wt[sel].sum().clamp_min(1e-12)
            reg = sum((p ** 2).sum() for n_, p in net.named_parameters() if n_.endswith("weight"))
            loss = loss + lam * reg
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net, s


@torch.no_grad()
def frame_logits_all(D, net, s, tref, mode, m, vids=None):
    """Frame logits for every frame of the given videos (default: all). Returns array aligned to frames of vids."""
    if vids is None:
        vids = np.arange(len(D["names"]))
    gframes = np.flatnonzero(np.isin(D["FV"], vids))
    out = np.zeros(len(gframes), np.float32)
    mm = None if mode == "global" else m
    net.eval()
    for b in range(0, len(gframes), 2048):
        g = gframes[b:b + 2048]
        f = to_features(raw_feats(D, g, tref, mode), s, mode)
        out[b:b + len(g)] = frame_logit(net(f), mm).numpy()
    net.train()
    return gframes, out


# ------------------------------------------------------------------ post-processing (causal)
def causal_mean(x, n):
    c = np.concatenate([[0.0], np.cumsum(x, dtype=np.float64)])
    i = np.arange(len(x))
    start = np.maximum(0, i - n + 1)
    return (c[i + 1] - c[start]) / (i + 1 - start)


def causal_min(x, L):
    if L == 1:
        return x.astype(np.float64)
    xp = np.concatenate([np.full(L - 1, np.inf), x.astype(np.float64)])
    return np.array([xp[i:i + L].min() for i in range(len(x))])


def series(g, n, L):
    """g: frame logits of one video. Returns (S, A, video_score)."""
    P = causal_mean(g, n)
    S = causal_min(P, L)
    valid = np.arange(len(g)) >= L - 1
    A = np.where(valid, S, FILL)
    vs = float(S[valid].max()) if valid.any() else float(S.max())
    return S, A, vs


def split_series(FL, D, vids, n, L):
    """Per-video series for the given video indices from the frame-logit array aligned to vids."""
    out_S, out_A, out_v = [], [], []
    pos = 0
    for v in vids:
        T = int(D["T"][v])
        S, A, vs = series(FL[pos:pos + T], n, L)
        out_S.append(S); out_A.append(A); out_v.append(vs)
        pos += T
    return out_S, out_A, np.array(out_v)


def threshold_grid(A_list):
    vals = np.concatenate([a[a > FILL / 2] for a in A_list])
    return np.unique(np.quantile(vals, np.linspace(0, 1, 101)))


def choose_theta(times, A_list, lab, ons):
    grid = threshold_grid(A_list)
    th, f = NC.select_threshold(times, A_list, lab, ons, grid)
    return th, f


def alarms(times, A_list, th):
    return NC.alarms_for(times, A_list, th)


def cfg_key(d):
    return "|".join(f"{k}={d[k]}" for k in sorted(d))
