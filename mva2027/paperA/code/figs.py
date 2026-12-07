"""Qualitative figures: persistent-change maps on frames, test positives (static, dynamic, night) and one negative.

Columns: frame | DINOv2 persistent-change map | pixel persistent-change map (chosen configs).
The frame is the sample of maximum persistent area for that video. Only rendered PNGs are saved.
"""
import os
import sys
import json
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rule import run_length_persist  # noqa: E402
from series import ref_novelty, l2n, PIX, FEAT  # noqa: E402
from evaluate import load_meta  # noqa: E402

RAW = "/home/user/mivia_raw"
RES = "/home/user/SENTINEL-E/mva2027/paperA/results"
FIGS = os.path.join(RES, "figs")


def read_frame(split, video, native_idx):
    cap = cv2.VideoCapture(os.path.join(RAW, split, "videos", video + ".mp4"))
    i = 0
    frame = None
    while i <= native_idx:
        if not cap.grab():
            break
        if i == native_idx:
            ok, frame = cap.retrieve()
        i += 1
    cap.release()
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def dino_map(split, video, cfg):
    d = np.load(os.path.join(FEAT, split, video + ".npz"))
    F = l2n(d["patches"].astype(np.float32).reshape(len(d["t"]), 256, 384))
    _, B = ref_novelty(F, cfg["tau"], cfg["alpha"])
    P = run_length_persist(B, cfg["L"]).reshape(-1, 16, 16)
    areas = P.reshape(len(P), -1).sum(1)  # total persistent cells (for frame choice)
    return P, d["idx"]


def pixel_map(split, video, cfg):
    d = np.load(os.path.join(PIX, split, video + ".npz"))
    L_ = d["fgL1" if cfg["long"] == "L1" else "fgL2"]
    T = L_.shape[0]
    Lf = L_.reshape(T, -1).astype(np.float32) / 255.0
    B = Lf >= cfg["tau"]
    if cfg["mode"] == "nS":
        B = B & (d["fgS"].reshape(T, -1).astype(np.float32) / 255.0 < cfg["tau"])
    B[0] = False
    return run_length_persist(B, cfg["L"]).reshape(-1, 36, 64), d["idx"]


def overlay(frame, cell_mask, alpha=0.5):
    H, W = frame.shape[:2]
    up = cv2.resize(cell_mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
    out = frame.copy()
    out[up] = (0.5 * out[up] + 0.5 * np.array([255, 40, 40])).astype(np.uint8)
    return out


def area_of(P):
    return np.array([cv2.connectedComponentsWithStats(p.astype(np.uint8), connectivity=4)[2][1:, 4].max()
                     if p.any() else 0 for p in P])


def main():
    os.makedirs(FIGS, exist_ok=True)
    chosen = json.load(open(os.path.join(RES, "chosen_config.json")))["frozen_configs"]
    dcfg = chosen["dino_persist"]["cfg"]
    pcfg = chosen["pixel_persist"]["cfg"]
    tres = json.load(open(os.path.join(RES, "test_results.json")))["dino_persist"]["per_video"]
    meta = load_meta()
    vid_info = {v: i for i, v in enumerate(meta["video"])}

    pos = [r for r in tres if r["label"] and r["max_area"] > 0]

    def grab(pred):
        c = [r for r in pos if pred(vid_info[r["video"]])]
        c.sort(key=lambda r: -r["max_area"])
        return c[0] if c else None

    negs = sorted([r for r in tres if not r["label"]], key=lambda r: -r["max_area"])
    picks = [
        ("pos_static_day", grab(lambda i: meta["etype"][i] == "static dumping" and meta["tod"][i] == "day")),
        ("pos_dynamic_day", grab(lambda i: meta["etype"][i] == "dynamic dumping" and meta["tod"][i] == "day")),
        ("pos_static_night", grab(lambda i: meta["etype"][i] == "static dumping" and meta["tod"][i] == "night")),
        ("neg_highest_score", negs[0] if negs else None),
    ]
    info = []
    for name, r in picks:
        if r is None:
            continue
        v = r["video"]
        Pd, idx = dino_map("test", v, dcfg)
        Pp, idx_p = pixel_map("test", v, pcfg)
        t_star = int(np.argmax(area_of(Pd)))
        frame = read_frame("test", v, int(idx[t_star]))
        H, W = frame.shape[:2]
        dmap = cv2.resize(Pd[t_star].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        pmap = cv2.resize(Pp[t_star].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), dpi=100)
        ax[0].imshow(frame)
        ax[0].set_title(f"{v}, t={idx[t_star] / 25.0:.1f}s, label={'pos' if r['label'] else 'neg'}", fontsize=8)
        ax[1].imshow(overlay(frame, dmap))
        ax[1].set_title("DINOv2 persistent patches (rule)", fontsize=8)
        ax[2].imshow(overlay(frame, pmap))
        ax[2].set_title("pixel persistent blocks (rule)", fontsize=8)
        for a in ax:
            a.axis("off")
        fig.tight_layout()
        path = os.path.join(FIGS, f"{name}.png")
        fig.savefig(path, dpi=110)
        plt.close(fig)
        info.append(dict(name=name, file=path, video=v, label=r["label"], onset=r["onset"],
                         max_area_dino=r["max_area"], t_star_s=float(idx[t_star] / 25.0)))
    json.dump(info, open(os.path.join(RES, "figs_index.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
