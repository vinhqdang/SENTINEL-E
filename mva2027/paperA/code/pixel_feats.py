"""Pixel representation for Paper A: block-level foreground fractions from three MOG2 models.

Run with:  python3 -I /home/user/SENTINEL-E/mva2027/paperA/code/pixel_feats.py [--limit N] [--splits train test]

Frames are the same 2 fps samples as the DINOv2 features (native indices read from the
dinov2_s npz). Each sampled frame is resized to 320x180 (INTER_AREA) and fed to:
  L1: MOG2 long-rate model, learningRate 0.002 per sample (slow reference)
  L2: MOG2 long-rate model, learningRate 0.010 per sample
  S : MOG2 short-rate model, learningRate 0.100 per sample (fast, absorbs transients)
The foreground mask (255 = foreground, shadows disabled) is averaged over 5x5 blocks
(giving a 36x64 grid), stored as uint8 fractions (0..255).
Raw videos are untrusted: decoded with OpenCV only.
"""
import os
import sys
import time
import json
import argparse
import logging

import cv2
import numpy as np

cv2.setNumThreads(1)

RAW = "/home/user/mivia_raw"
FEAT = "/home/user/mva_feats/dinov2_s"
OUT = "/home/user/mva_cache/paperA/pix"
LOG = "/home/user/runlogs/paperA_pixel.log"
W, H, BLK = 320, 180, 5
ALPHAS = {"L1": 0.002, "L2": 0.010, "S": 0.100}

log = logging.getLogger("pixel")


def run_video(split, video, dino_npz):
    idx_wanted = np.load(dino_npz)["idx"]
    want = set(int(i) for i in idx_wanted)
    last = int(idx_wanted.max())
    cap = cv2.VideoCapture(os.path.join(RAW, split, "videos", video + ".mp4"))
    if not cap.isOpened():
        raise RuntimeError("OpenCV cannot open video")
    mogs = {k: cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=False)
            for k in ALPHAS}
    out = {k: [] for k in ALPHAS}
    ts, got = [], []
    t_apply = 0.0
    i = 0
    while i <= last:
        if not cap.grab():
            break
        if i in want:
            ok, fr = cap.retrieve()
            if ok and fr is not None:
                small = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)
                t0 = time.perf_counter()
                for k, a in ALPHAS.items():
                    m = mogs[k].apply(small, learningRate=a)
                    b = m.reshape(H // BLK, BLK, W // BLK, BLK).mean(axis=(1, 3)) / 255.0
                    out[k].append(np.round(b * 255).astype(np.uint8))
                t_apply += time.perf_counter() - t0
                got.append(i)
        i += 1
    cap.release()
    idx_got = np.asarray(got, dtype=np.int64)
    if not np.array_equal(idx_got, idx_wanted):
        raise RuntimeError(f"frame index mismatch: got {len(idx_got)} want {len(idx_wanted)}")
    return {k: np.stack(v) for k, v in out.items()}, idx_got, t_apply


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(LOG), exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(LOG, mode="a"), logging.StreamHandler(sys.stdout)])
    n = 0
    for split in args.splits:
        os.makedirs(os.path.join(OUT, split), exist_ok=True)
        for dino in sorted(os.listdir(os.path.join(FEAT, split))):
            video = dino[:-4]
            dst = os.path.join(OUT, split, video + ".npz")
            if os.path.exists(dst):
                continue
            if args.limit and n >= args.limit:
                return
            t0 = time.time()
            arrs, idx, t_apply = run_video(split, video, os.path.join(FEAT, split, dino))
            tmp = dst + ".tmp.npz"
            np.savez(tmp, idx=idx, fgL1=arrs["L1"], fgL2=arrs["L2"], fgS=arrs["S"],
                     t_apply=np.float64(t_apply), t_total=np.float64(time.time() - t0))
            os.replace(tmp, dst)
            n += 1
            log.info("%s/%s T=%d apply=%.2fs total=%.1fs", split, video, len(idx), t_apply, time.time() - t0)
    log.info("DONE %d videos", n)


if __name__ == "__main__":
    main()
