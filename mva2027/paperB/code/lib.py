"""Paper B shared code: data, causal pooling, train-only threshold search, metrics, probes and baselines.

All frame scores are logit-like (higher = more dumping-like). Times are seconds at 2 fps.
"""
import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

META = "/home/user/SENTINEL-E/mva2027/common/mivia_meta.json"
FEAT = "/home/user/mva_feats"
CACHE = "/home/user/mva_cache/paperB"
DIRS = {"siglip": ("siglip_b", "emb"), "dino": ("dinov2_s", "cls"), "r2p1d": ("r2p1d", "feat")}
CTX_SEC = 4.0          # temporal context for probes: mean of the last 4 s (causal)
ONSET_TOL = 2.0        # protocol: alarm TP only if alarm >= onset - 2 s
NGRID = [1, 2, 4, 6, 8, 12, 16]   # causal pooling window in samples (2 fps): n/2 seconds
CONT = (5.0, 10.0, 10.0)           # contest window [g-5, g+10], Tmax = 10 s (WACVW 2026 overview)
C_GRID = [0.1, 1.0, 10.0, 100.0, 1000.0]
K_SHOT = [5, 10, 20, 50, 100, 200]
N_DRAWS = 10


# ------------------------------------------------------------------ data
def load_videos():
    m = json.load(open(META, encoding="utf-8"))
    vids = []
    for v in m["videos"]:
        et = v["event_type"] or ""
        typ = "static" if "static" in et else ("dynamic" if "dynamic" in et else "normal")
        lab = bool(v["label"])
        vids.append(dict(split=v["split"], name=v["video"], label=lab,
                         onset=float(v["onset_s"]) if lab else np.nan,
                         typ=typ, tod=v["time_of_day"]))
    return vids


def causal_time_mean(X, t, sec):
    """Causal mean of X over samples with t_j in (t_i - sec, t_i]."""
    C = np.vstack([np.zeros((1, X.shape[1]), np.float64), np.cumsum(X, 0, dtype=np.float64)])
    start = np.searchsorted(t, t - sec, side="right")
    idx = np.arange(len(t))
    cnt = (idx + 1) - start
    return ((C[idx + 1] - C[start]) / cnt[:, None]).astype(np.float32)


def load_feats(mod, vids):
    d, key = DIRS[mod]
    out = []
    for v in vids:
        z = np.load(f"{FEAT}/{d}/{v['split']}/{v['name']}.npz")
        X = z[key].astype(np.float32).reshape(len(z["t"]), -1)
        X = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
        t = z["t"].astype(np.float64)
        ctx = causal_time_mean(X, t, CTX_SEC)
        out.append(dict(X=X, t=t, ctx=ctx, _F=np.hstack([X, ctx]),
                        y_valid=(t >= v["onset"]) if v["label"] else np.ones(len(t), bool)))
    return out


def frame_targets(vids, fe, ids):
    """Onset-aware frame labels: positives after onset = 1 (pre-onset dropped), negatives all 0."""
    Xs, ys, ws = [], [], []
    for i in ids:
        f, v = fe[i], vids[i]
        valid = f["y_valid"]
        Xs.append(f["_F"][valid]); ys.append(np.full(valid.sum(), float(v["label"])))
    X = np.vstack(Xs).astype(np.float64); y = np.concatenate(ys)
    w = np.empty_like(y)
    for c in (0.0, 1.0):
        m = y == c
        w[m] = 0.5 / max(m.sum(), 1)  # class-balanced, total weight 1
    return X, y, w


def pad(arrs, fill):
    Tm = max(len(a) for a in arrs)
    M = np.full((len(arrs), Tm), fill, dtype=np.float64)
    for i, a in enumerate(arrs):
        M[i, :len(a)] = a
    return M


def causal_mean(s, n):
    c = np.concatenate([[0.0], np.cumsum(s, dtype=np.float64)])
    i = np.arange(len(s))
    start = np.maximum(0, i + 1 - n)
    return (c[i + 1] - c[start]) / (i + 1 - start)


class Bundle:
    """Pooled frame scores of a set of videos, padded, plus labels and onsets."""

    def __init__(self, scores, times, lab, onset, n):
        self.n = n
        self.P = pad([causal_mean(s, n) for s in scores], -np.inf)
        self.T = pad(times, np.inf)
        self.lab = np.asarray(lab, bool)
        self.onset = np.where(self.lab, np.asarray(onset, float), 0.0)
        self.raw = scores
        self.times = times

    def sub(self, idx):
        b = Bundle.__new__(Bundle)
        b.n, b.raw, b.times = self.n, [self.raw[i] for i in idx], [self.times[i] for i in idx]
        b.P, b.T = self.P[idx], self.T[idx]
        b.lab, b.onset = self.lab[idx], self.onset[idx]
        return b

    @property
    def vmax(self):
        return self.P.max(1)


def sweep(B, thetas):
    """Vectorised protocol metrics for many thresholds at once."""
    thetas = np.asarray(thetas, float)
    K, (V, Tm) = len(thetas), B.P.shape
    M = B.P[None] >= thetas[:, None, None]
    anyv = M.any(2)
    first = M.argmax(2)
    ta = B.T[np.arange(V)[None, :], first]           # alarm time (K,V)
    pos, neg = B.lab[None, :], ~B.lab[None, :]
    on = B.onset[None, :]
    timely = anyv & pos & (ta >= on - ONSET_TOL)
    TP = timely.sum(1)
    FP = (anyv & neg).sum(1) + (anyv & pos & ~timely).sum(1)
    npos = B.lab.sum()
    FN = npos - TP
    F1 = 2 * TP / np.maximum(2 * TP + FP + FN, 1)
    P_ = TP / np.maximum(TP + FP, 1)
    R_ = TP / np.maximum(npos, 1)
    lo, hi, tmax = CONT
    inw = anyv & pos & (ta >= on - lo) & (ta <= on + hi)
    TPc = inw.sum(1)
    FPc = (anyv & neg).sum(1) + (anyv & pos & ~inw).sum(1)
    FNc = npos - TPc
    F1c = 2 * TPc / np.maximum(2 * TPc + FPc + FNc, 1)
    dev = np.abs(ta - on)
    mdev = np.where(inw, dev, 0).sum(1) / np.maximum(TPc, 1)
    Dnorm = np.where(TPc > 0, np.maximum(0.0, 1 - mdev / tmax), 0.0)
    return dict(F1=F1, P=P_, R=R_, TP=TP, FP=FP, FN=FN, F1c=F1c, Dnorm=Dnorm,
                alarm=anyv, ta=ta)


def auc(s, y):
    y = np.asarray(y, bool)
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def pick_theta(B, grid=201):
    """Threshold maximising protocol video F1 on B; ties -> middle of the tied candidates."""
    finite = B.P[np.isfinite(B.P)]
    cands = np.unique(np.quantile(finite, np.linspace(0, 1, grid)))
    f1 = sweep(B, cands)["F1"]
    best = f1.max()
    idx = np.where(np.isclose(f1, best, atol=1e-12))[0]
    return float(cands[idx[len(idx) // 2]]), float(best)


def frame_auc(B):
    """Frame-level AUC of pooled scores; pre-onset frames of positives are excluded."""
    s, y = [], []
    for i in range(len(B.P)):
        n = len(B.raw[i])
        p = B.P[i, :n]
        t = B.times[i]
        if B.lab[i]:
            m = t >= B.onset[i]
        else:
            m = np.ones(n, bool)
        s.append(p[m]); y.append(np.full(m.sum(), B.lab[i]))
    return auc(np.concatenate(s), np.concatenate(y))


def metrics_at(B, theta):
    r = sweep(B, [theta])
    out = {k: float(v[0]) for k, v in r.items() if k not in ("alarm", "ta")}
    out["AUC_v"] = auc(B.vmax, B.lab)
    out["AUC_f"] = frame_auc(B)
    ta, al = r["ta"][0], r["alarm"][0]
    tp = al & B.lab & (ta >= B.onset - ONSET_TOL)
    d = (ta - B.onset)[tp]
    out["delay_median"] = float(np.median(d)) if len(d) else np.nan
    out["delay_mean"] = float(np.mean(d)) if len(d) else np.nan
    out["FPR"] = float((al & ~B.lab).sum() / max((~B.lab).sum(), 1))
    return out


# ------------------------------------------------------------------ zero-shot SigLIP
def zs_scores(X, T, ls):
    """Per-frame logit difference: scale * (mean cos to positive prompts - mean cos to negative)."""
    S = X @ T.T
    return ls * (S[:, :8].mean(1) - S[:, 8:].mean(1))


def zs_head(T, ls):
    """Linear zero-shot head on raw SigLIP features (no bias: it cancels in the difference)."""
    return ls * (T[:8].mean(0) - T[8:].mean(0))


# ------------------------------------------------------------------ probes
def fit_lp(X, y, w, C, w0=None):
    """Weighted logistic regression with penalty 0.5*||theta - theta0||^2 and loss C*sum(w*BCE).
    theta0 = 0 gives the plain linear probe; theta0 = zero-shot head gives the CLAP-style probe.
    The bias is unpenalised."""
    D = X.shape[1]
    w0 = np.zeros(D) if w0 is None else w0

    def f(th):
        wv, b = th[:D], th[D]
        z = X @ wv + b
        L = np.sum(w * (np.logaddexp(0, z) - y * z))
        g = w * (expit(z) - y)
        val = C * L + 0.5 * np.sum((wv - w0) ** 2)
        grad = np.append(C * (X.T @ g) + (wv - w0), C * np.sum(g))
        return val, grad

    r = minimize(f, np.append(w0, 0.0), jac=True, method="L-BFGS-B", options=dict(maxiter=400))
    return r.x[:D], float(r.x[D])
