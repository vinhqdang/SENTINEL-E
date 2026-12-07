"""Per-video persistent-change series for each representation and grid configuration.

Writes /home/user/mva_cache/paperA/series/<rep>/<split>/<video>.npz with
  t      (T,) seconds
  area   (nC, T) int32 largest persistent component area (cells), one row per config
  win    (nC, T) float32 only for rep 'cls': persistent-novelty value (window min of novelty)
and /home/user/mva_cache/paperA/series/<rep>/configs.json (row order).

Representations
  dino: 16x16 patch grid, novelty = cosine distance to a per-patch reference.
        Reference = first sample; EMA(alpha) updated only where the cell is NOT novel
        (novel cells are frozen, so a deposit is not absorbed).
  cls : same rule on the single global CLS token (one cell, no spatial part).
  pix : 36x64 block grid (5x5 px blocks at 320x180). Novelty = fraction of
        foreground pixels from a MOG2 long-rate model (L1: 0.002, L2: 0.010 per sample),
        optionally AND NOT the short-rate model being foreground (mode 'nS').
        The first sample is never novel (MOG2 flags the whole first frame).
"""
import os
import sys
import json
import time
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rule import run_length_persist, area_series  # noqa: E402

FEAT = "/home/user/mva_feats/dinov2_s"
PIX = "/home/user/mva_cache/paperA/pix"
OUT = "/home/user/mva_cache/paperA/series"

P_GRID = [0.5, 1.0, 2.0, 4.0, 6.0]           # seconds (L = 1, 2, 4, 8, 12 samples)
DINO_TAU = [0.05, 0.10, 0.20, 0.35]           # cosine distance
CLS_TAU = [0.01, 0.03, 0.08, 0.15]
ALPHA_REF = [0.02, 0.10]                      # EMA rate of the reference
PIX_TAU = [0.3, 0.6]                          # block foreground fraction
PIX_LONG = ["L1", "L2"]
PIX_MODE = ["only", "nS"]
A_GRID_DINO = [2, 4, 8, 16]                   # cells (of 256)
A_GRID_PIX = [20, 40, 80, 160]                # blocks (of 2304)


def ref_novelty(F, tau, alpha):
    """F: (T, C, D) L2-normalised features. Returns novelty (T, C) and bool B (T, C)."""
    T, C, _ = F.shape
    R = F[0].copy()
    N = np.zeros((T, C), dtype=np.float32)
    B = np.zeros((T, C), dtype=bool)
    for t in range(1, T):
        cos = np.einsum("cd,cd->c", F[t], R)
        n = 1.0 - cos
        N[t] = n
        novel = n > tau
        B[t] = novel
        upd = (1 - alpha) * R + alpha * F[t]
        upd /= np.linalg.norm(upd, axis=-1, keepdims=True) + 1e-12
        R = np.where(novel[:, None], R, upd)
    return N, B


def window_min(N, L):
    """Causal min over the last L samples (per cell) of novelty N (T, C)."""
    T = N.shape[0]
    out = np.zeros_like(N)
    for t in range(T):
        lo = max(0, t - L + 1)
        out[t] = N[lo:t + 1].min(axis=0)
    return out


def l2n(x):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def dino_video(npz):
    d = np.load(npz)
    t = d["t"]
    F = l2n(d["patches"].astype(np.float32).reshape(len(t), 256, 384))
    cls = l2n(d["cls"].astype(np.float32))[:, None, :]
    rows, cfgs = [], []
    for tau in DINO_TAU:
        for alpha in ALPHA_REF:
            _, B = ref_novelty(F, tau, alpha)
            for P in P_GRID:
                L = int(round(P * 2))
                Pm = run_length_persist(B, L)
                rows.append(area_series(Pm, (16, 16)))
                cfgs.append(dict(rep="dino", tau=tau, alpha=alpha, P=P, L=L))
    rows_c, win_c, cfgs_c = [], [], []
    for tau in CLS_TAU:
        for alpha in ALPHA_REF:
            N, B = ref_novelty(cls, tau, alpha)
            for P in P_GRID:
                L = int(round(P * 2))
                Pm = run_length_persist(B, L)
                rows_c.append(area_series(Pm, (1, 1)))
                win_c.append(window_min(N, L)[:, 0])
                cfgs_c.append(dict(rep="cls", tau=tau, alpha=alpha, P=P, L=L))
    return t, np.stack(rows), cfgs, np.stack(rows_c), np.stack(win_c), cfgs_c


def pix_video(npz):
    d = np.load(npz)
    idx_t = d["idx"]
    fps_t = None
    S = d["fgS"].reshape(len(idx_t), -1).astype(np.float32) / 255.0
    rows, cfgs = [], []
    for lk in PIX_LONG:
        Lf = d["fgL1" if lk == "L1" else "fgL2"].reshape(len(idx_t), -1).astype(np.float32) / 255.0
        for mode in PIX_MODE:
            for tau in PIX_TAU:
                B = Lf >= tau
                if mode == "nS":
                    B = B & (S < tau)
                B[0] = False  # first MOG2 frame is all foreground
                for P in P_GRID:
                    L = int(round(P * 2))
                    Pm = run_length_persist(B, L)
                    rows.append(area_series(Pm, (36, 64)))
                    cfgs.append(dict(rep="pix", long=lk, mode=mode, tau=tau, P=P, L=L))
    return np.stack(rows), cfgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", nargs="+", default=["dino", "pix"])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    done = 0
    for split in ["train", "test"]:
        for rep in args.reps:
            os.makedirs(os.path.join(OUT, rep, split), exist_ok=True)
        for fn in sorted(os.listdir(os.path.join(FEAT, split))):
            video = fn[:-4]
            if args.limit and done >= args.limit:
                break
            if "dino" in args.reps:
                dst = os.path.join(OUT, "dino", split, video + ".npz")
                if not os.path.exists(dst):
                    t, A, cfg, Ac, Wc, cfgc = dino_video(os.path.join(FEAT, split, fn))
                    tmp = dst + ".tmp.npz"
                    np.savez(tmp, t=t, area=A.astype(np.int32))
                    os.replace(tmp, dst)
                    dst_c = os.path.join(OUT, "cls", split, video + ".npz")
                    os.makedirs(os.path.dirname(dst_c), exist_ok=True)
                    tmp = dst_c + ".tmp.npz"
                    np.savez(tmp, t=t, area=Ac.astype(np.int32), win=Wc.astype(np.float32))
                    os.replace(tmp, dst_c)
                    if done == 0:
                        json.dump(cfg, open(os.path.join(OUT, "dino", "configs.json"), "w"), indent=1)
                        json.dump(cfgc, open(os.path.join(OUT, "cls", "configs.json"), "w"), indent=1)
                        json.dump(dict(dino_a=A_GRID_DINO), open(os.path.join(OUT, "dino", "a_grid.json"), "w"))
            if "pix" in args.reps:
                pn = os.path.join(PIX, split, video + ".npz")
                if os.path.exists(pn):
                    dst = os.path.join(OUT, "pix", split, video + ".npz")
                    if not os.path.exists(dst):
                        A, cfgp = pix_video(pn)
                        t = np.load(os.path.join(FEAT, split, fn))["t"]
                        tmp = dst + ".tmp.npz"
                        np.savez(tmp, t=t, area=A.astype(np.int32))
                        os.replace(tmp, dst)
                        if not os.path.exists(os.path.join(OUT, "pix", "configs.json")):
                            json.dump(cfgp, open(os.path.join(OUT, "pix", "configs.json"), "w"), indent=1)
                            json.dump(dict(pix_a=A_GRID_PIX), open(os.path.join(OUT, "pix", "a_grid.json"), "w"))
            done += 1
            if done % 50 == 0:
                print(f"{done} videos {time.time() - t0:.0f}s", flush=True)
    print("done", done, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
