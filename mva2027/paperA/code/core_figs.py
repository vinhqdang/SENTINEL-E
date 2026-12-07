#!/usr/bin/env python3
"""CORE: localisation figures (frame + cell-score heatmap) from the final CORE model.

Run: python3 -I /home/user/SENTINEL-E/mva2027/paperA/code/core_figs.py --split test|train
Videos are chosen by a fixed rule (first videos in metadata order), not by score:
  test:  first static TP, first dynamic TP (alarm >= onset - 2 s, chosen threshold), first negative with an alarm.
  train: same rule applied to the 400 training videos (in-sample illustration; used only if the gate fails).
Frames are read with OpenCV (untrusted data, never executed) and only downscaled overlays are saved.
Cell heatmap = CORE cell logit z_t(c) at the alarm sample (or at the mid-video sample if no alarm).
"""
import os
import sys
import json
import argparse

sys.path.insert(0, "/home/user/SENTINEL-E/mva2027/paperA/code")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import cv2  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import core_lib as C  # noqa: E402
import null_controls as NC  # noqa: E402

FIG = os.path.join(C.RES, "figs")
FEAT = "/home/user/mva_feats/dinov2_s"
RAW = "/home/user/mivia_raw"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "train"])
    args = ap.parse_args()
    os.makedirs(FIG, exist_ok=True)
    D = C.load_all()
    model = torch.load(os.path.join("/home/user/mva_cache/paperA/core", "final_core.pt"), weights_only=False)
    cfg = model["cfg"]
    net = C.Scorer(cfg["scorer"])
    net.load_state_dict(model["state"])
    net.eval()
    s, tref, mode = model["s"], (cfg["T_ref_s"] or 1.0), cfg["mode"]
    theta, n, L = model["theta"], cfg["pool_n"], cfg["persist_L"]
    vids = C.te_idx(D) if args.split == "test" else C.tr_idx(D)
    pick = {}
    for v in vids:
        g = C.frame_logits_all(D, net, s, tref, mode, cfg["m"], vids=np.array([v]))[1]
        S, A, _ = C.series(g, n, L)
        al = NC.first_cross(D["times"][v], A, theta)
        lab, onset = D["lab"][v], D["ons"][v]
        if lab and np.isfinite(al) and al >= onset - NC.TOL:
            key = "static" if D["typ"][v] == "static" else ("dynamic" if D["typ"][v] == "dynamic" else None)
            if key and key not in pick:
                pick[key] = (v, al)
        if (not lab) and np.isfinite(al) and "negative" not in pick:
            pick["negative"] = (v, al)
        if len(pick) == 3:
            break
    print("picked:", {k: (D["names"][v], float(a)) for k, (v, a) in pick.items()}, flush=True)
    for key, (v, al) in pick.items():
        t = D["times"][v]
        ti = int(np.argmin(np.abs(t - al))) if np.isfinite(al) else len(t) // 2
        name, split = D["names"][v], D["split"][v]
        gf = np.flatnonzero(D["FV"] == v)
        g_idx = gf[ti:ti + 1]
        feats = C.to_features(C.raw_feats(D, g_idx, tref, mode), s, mode)
        with torch.no_grad():
            z = net(feats)[0].numpy()
        heat = z.reshape(8, 8)
        cap = cv2.VideoCapture(os.path.join(RAW, split, "videos", name + ".mp4"))
        native = np.load(os.path.join(FEAT, split, name + ".npz"))["idx"][ti]
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(native))
        ok, frame = cap.read()
        cap.release()
        if not ok:
            print("could not read frame for", name)
            continue
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame.shape[:2]
        up = cv2.resize(heat.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        lo, hi = np.percentile(heat, 5), np.percentile(heat, 99.5)
        up = np.clip((up - lo) / max(hi - lo, 1e-6), 0, 1)
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), dpi=90)
        small = cv2.resize(frame, (360, int(360 * h / w)), interpolation=cv2.INTER_AREA)
        ax[0].imshow(small)
        ax[0].set_title(f"{name} frame at t={t[ti]:.1f}s", fontsize=8)
        ax[1].imshow(small)
        ax[1].imshow(cv2.resize(up, (small.shape[1], small.shape[0])), cmap="inferno", alpha=0.5)
        ax[1].set_title("cell logit (8x8) overlay", fontsize=8)
        onset_txt = f"onset {D['ons'][v]:.1f}s" if D["lab"][v] else "negative"
        alarm_txt = f"alarm {al:.1f}s" if np.isfinite(al) else "no alarm"
        fig.suptitle(f"{key}: {onset_txt}, {alarm_txt} (CORE, {args.split} split)", fontsize=8)
        for a in ax:
            a.axis("off")
        fig.tight_layout()
        out = os.path.join(FIG, f"core_{args.split}_{key}_{name}.png")
        fig.savefig(out, dpi=90)
        plt.close(fig)
        print("wrote", out, os.path.getsize(out), "bytes", flush=True)


if __name__ == "__main__":
    main()
