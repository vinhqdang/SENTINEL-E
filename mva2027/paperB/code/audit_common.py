"""Shared helpers for the Paper B scene-shortcut audit.

Read-only use of lib.py and s02_run.py (existing main-study code is imported, never edited).
Outputs go to results/audit/ (JSON, AUDIT.md, figs/) and intermediate pickles to mva_cache/paperB/audit/.
Run scripts with: python3 -I audit_*.py   (the code directory is inserted explicitly).
"""
import os
import sys
import json

CODE = "/home/user/SENTINEL-E/mva2027/paperB/code"
RES = "/home/user/SENTINEL-E/mva2027/paperB/results/audit"
FIG = os.path.join(RES, "figs")
AUD = "/home/user/mva_cache/paperB/audit"
for _p in (RES, FIG, AUD):
    os.makedirs(_p, exist_ok=True)
if CODE not in sys.path:
    sys.path.insert(0, CODE)

import numpy as np
import lib as L
import s02_run as S2
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.model_selection import StratifiedKFold, GroupKFold

K = L.K_SHOT                 # 5, 10, 20, 50, 100, 200
N_DRAWS = L.N_DRAWS          # 10 shared draws
MODS = ["siglip", "dino"]
DISJ_SIM = 0.9               # scene-disjoint: no train video with scene similarity > 0.9
BASE_SEC = 2.0               # baseline window (seconds, causal from video start)
MIN_ONSET = 4.0              # onset >= 4 s for within-video onset AUC / pre-onset probe
CUTS = [0.05, 0.10, 0.15]    # scene-cluster distance cuts (main cut 0.10)
MAIN_CUT = 0.10
GRID_C = L.C_GRID
ROOT_PROMPTS = os.path.join(CODE, "prompts.json")


def env():
    """All 500 videos, frame features for SigLIP and DINOv2, label/split arrays, train/test ids."""
    V = L.load_videos()
    FE = {m: L.load_feats(m, V) for m in MODS}
    y = np.array([v["label"] for v in V], bool)
    onset = np.array([v["onset"] for v in V], float)
    split = np.array([v["split"] for v in V])
    tr = np.where(split == "train")[0]
    te = np.where(split == "test")[0]
    return V, FE, y, onset, tr, te


def text_ctx():
    tz = np.load(f"{L.CACHE}/text_emb.npz")
    T = tz["emb"].astype(np.float32)
    ls = float(tz["logit_scale"])
    npos = int(tz["n_pos"])
    zs_head = (ls * (T[:npos].mean(0) - T[npos:].mean(0))).astype(np.float32)
    return dict(zs_head=zs_head, T=T, ls=ls, npos=npos)


def scene_desc(FE):
    """Scene descriptor: per-video temporal median of L2-normalised DINOv2 CLS, re-normalised."""
    S = np.array([np.median(f["X"], 0) for f in FE["dino"]], dtype=np.float64)
    return S / np.linalg.norm(S, axis=1, keepdims=True)


def scene_linkage(S):
    return linkage(S, "average", metric="cosine")


def clusters(Z, cut):
    return fcluster(Z, cut, "distance")


def base_mean(f, key):
    return f[key][f["t"] < BASE_SEC].mean(0)


def ff_fe(FE_m):
    """First-frame probe features: one row per video (frame 0, raw normalised embedding)."""
    out = []
    for f in FE_m:
        x0 = f["X"][:1].copy()
        out.append(dict(X=f["X"][:1], t=f["t"][:1], _F=x0, y_valid=np.ones(1, bool)))
    return out


def delta_fe(FE_m):
    """De-biased delta probe: [x_t - mean(x over t<2 s), ctx_t - mean(ctx over t<2 s)] (causal)."""
    out = []
    for f in FE_m:
        b = base_mean(f, "X")
        bc = base_mean(f, "ctx")
        F = np.hstack([f["X"] - b, f["ctx"] - bc])
        out.append(dict(X=f["X"], t=f["t"], ctx=f["ctx"], _F=F, y_valid=f["y_valid"]))
    return out


def weights(yy):
    yy = np.asarray(yy, float)
    w = np.empty_like(yy)
    n1 = max((yy == 1).sum(), 1); n0 = max((yy == 0).sum(), 1)
    w[yy == 1] = 0.5 / n1
    w[yy == 0] = 0.5 / n0
    return w


def fit_score(Xtr, ytr, C, Xev):
    ytr = np.asarray(ytr, float)
    th, b = L.fit_lp(np.asarray(Xtr, np.float64), ytr, weights(ytr), C)
    return np.asarray(Xev, np.float64) @ th + b


def onset_eligible(te, y, onset):
    """Positions (within the test list) of positives with onset >= 4 s."""
    return np.array([j for j, i in enumerate(te) if y[i] and onset[i] >= MIN_ONSET], int)


def onset_aucs(B, elig):
    """Within-video onset AUC per eligible positive: frames t >= onset (pos) vs t < onset-2 s (neg),
    using the arm's causally pooled per-frame score."""
    out = np.full(len(elig), np.nan)
    for r, j in enumerate(elig):
        t = B.times[j]
        p = B.P[j, :len(t)]
        on = B.onset[j]
        pos = t >= on
        neg = t < on - L.ONSET_TOL
        m = pos | neg
        if pos.any() and neg.any():
            out[r] = L.auc(p[m], pos[m])
    return out


def base_video_scores(B):
    """Baseline-referenced video score: max_t s(t) - mean of s(t) over t < 2 s (pooled score s)."""
    s = np.zeros(len(B.times))
    for j in range(len(B.times)):
        t = B.times[j]
        p = B.P[j, :len(t)]
        s[j] = p.max() - p[t < BASE_SEC].mean()
    return s


def disjoint_positions(S, tr, te):
    """Positions in the test list whose maximum similarity to any train scene is <= DISJ_SIM."""
    sim = S[te] @ S[tr].T
    return np.where(sim.max(1) <= DISJ_SIM)[0]


def boot_ci(x, n_boot=2000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return dict(mean=float("nan"), lo=float("nan"), hi=float("nan"), n=0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(1)
    return dict(mean=float(x.mean()), lo=float(np.percentile(means, 2.5)),
                hi=float(np.percentile(means, 97.5)), n=int(len(x)))


def dump(obj, path):
    def conv(o):
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, np.ndarray):
            return conv(o.tolist())
        if isinstance(o, (np.floating,)):
            return None if not np.isfinite(o) else float(o)
        if isinstance(o, float):
            return None if not np.isfinite(o) else o
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        return o
    with open(path, "w", encoding="utf-8") as f:
        json.dump(conv(obj), f, indent=1)
