#!/usr/bin/env python3
"""Causal R(2+1)D-18 (Kinetics-400) clip features at the 2 fps sample times (CPU).

For each 2 fps sample at native frame index i, the clip is 16 native frames ending at i
(causal), taken every `step` native frames so the clip spans ~2 s; indices before the
start of the video repeat the first frame. Frames are pre-downscaled to short side 180
(INTER_AREA), then the weights' own transform (resize 128x171, centre crop 112, Kinetics
mean/std) is applied. Output: 512-d pooled features per sample.

Usage (run with -I):
    python3 -I /home/user/SENTINEL-E/mva2027/common/extract_r2plus1d.py [--splits train test] [--limit N]
"""
import os
import sys

REPO_COMMON = "/home/user/SENTINEL-E/mva2027/common"
if REPO_COMMON not in sys.path:
    sys.path.insert(0, REPO_COMMON)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import glob
import math
import time
from collections import deque

import cv2
import numpy as np

import extract_features as ef

CLIP_LEN = 16
CLIP_SPAN_S = 2.0
SHORT_SIDE = 180
BATCH = 8
OUT_ROOT = "/home/user/mva_feats/r2p1d"
ef.LOG_PATH = "/home/user/runlogs/mva_r2p1d.log"
log = ef.log


class R2Plus1D:
    def __init__(self, threads):
        import torch
        from torchvision.models.video import r2plus1d_18, R2Plus1D_18_Weights
        torch.set_num_threads(threads)
        self.torch = torch
        self.tr = R2Plus1D_18_Weights.KINETICS400_V1.transforms()
        m = r2plus1d_18(weights=R2Plus1D_18_Weights.KINETICS400_V1)
        m.fc = torch.nn.Identity()  # 512-d pooled feature
        self.m = m.eval()

    def preprocess(self, frames):  # list of (H,W,3) uint8 RGB, same size -> (3,16,112,112) float
        x = self.torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)  # (T,C,H,W)
        return self.tr(x)

    def forward(self, clips):  # list of (3,T,112,112)
        with self.torch.inference_mode():
            return self.m(self.torch.stack(clips)).numpy().astype(np.float32)


def short_side(rgb, s=SHORT_SIDE):
    h, w = rgb.shape[:2]
    sc = s / min(h, w)
    return cv2.resize(rgb, (max(s, round(w * sc)), max(s, round(h * sc))), interpolation=cv2.INTER_AREA)


def process_video(model, path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError("OpenCV cannot open video")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 0:
        fps = 25.0
    step = max(1, round(fps * CLIP_SPAN_S / (CLIP_LEN - 1)))
    span = (CLIP_LEN - 1) * step
    buf = deque(maxlen=span + 1)  # (native index, frame), consecutive indices
    first = None
    k, target, i = 0, 0, 0
    batch, feats, ts, idxs = [], [], [], []
    t_dec = t_model = 0.0
    t0 = time.perf_counter()

    def flush():
        nonlocal batch, t_model
        if batch:
            t1 = time.perf_counter()
            feats.append(model.forward(batch))
            t_model += time.perf_counter() - t1
            batch = []

    while True:
        if not cap.grab():
            break
        ok, frame = cap.retrieve()
        if not ok or frame is None:
            log.warning("%s: retrieve failed at native frame %d, stopping", path, i)
            break
        small = short_side(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        buf.append((i, small))
        if first is None:
            first = small
        if i == target:
            frames = []
            for j in range(CLIP_LEN):
                m = i - step * (CLIP_LEN - 1 - j)
                frames.append(first if m < 0 else buf[m - buf[0][0]][1])
            batch.append(model.preprocess(frames))
            idxs.append(i)
            ts.append(i / fps)
            if len(batch) == BATCH:
                flush()
            k += 1
            target = int(round(k * fps / ef.SAMPLE_FPS))
            if target <= i:
                target = i + 1
        i += 1
    flush()
    cap.release()
    t_dec = time.perf_counter() - t0 - t_model
    if not idxs:
        raise RuntimeError("no clips produced")
    return {"feat": np.concatenate(feats), "t": np.asarray(ts, dtype=np.float64),
            "idx": np.asarray(idxs, dtype=np.int64), "n": len(idxs), "native": i,
            "decode_s": t_dec, "model_s": t_model, "fps": fps, "step": step}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=list(ef.SPLITS), choices=ef.SPLITS)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()
    ef.setup_logging()

    jobs = []
    for split in args.splits:
        for p in sorted(glob.glob(os.path.join(ef.RAW_ROOT, split, "videos", "*.mp4"))):
            jobs.append((split, os.path.splitext(os.path.basename(p))[0], p))
    if args.limit:
        jobs = jobs[:args.limit]
    pending = []
    for split, stem, p in jobs:
        out = os.path.join(OUT_ROOT, split, stem + ".npz")
        if os.path.exists(out + ".tmp"):
            os.remove(out + ".tmp")
        if not os.path.exists(out):
            pending.append((split, stem, p, out))
    log.info("r2p1d start: %d listed, %d pending, threads=%d", len(jobs), len(pending), args.threads)
    if not pending:
        return
    model = R2Plus1D(args.threads)
    t_start = time.perf_counter()
    tot_n = 0
    tot_model = tot_dec = 0.0
    failures = []
    for k, (split, stem, p, out) in enumerate(pending, 1):
        try:
            r = process_video(model, p)
        except Exception as e:
            failures.append(f"{split}/{stem}")
            log.error("FAILED r2p1d %s/%s: %s: %s", split, stem, type(e).__name__, e)
            continue
        mb = ef.save_npz(out, feat=r["feat"], t=r["t"], idx=r["idx"]) / 2**20
        tot_n += r["n"]
        tot_model += r["model_s"]
        tot_dec += r["decode_s"]
        el = time.perf_counter() - t_start
        log.info("r2p1d [%d/%d] %s/%s clips=%d native=%d fps=%.2f step=%d decode=%.1fs model=%.1fs (%.2f clip/s) mb=%.3f eta=%.1fmin",
                 k, len(pending), split, stem, r["n"], r["native"], r["fps"], r["step"],
                 r["decode_s"], r["model_s"], r["n"] / max(r["model_s"], 1e-9), mb,
                 el / k * (len(pending) - k) / 60)
    el = time.perf_counter() - t_start
    log.info("r2p1d DONE in %.1f min: clips=%d model %.2f clip/s | decode %.2f clip/s | failures=%d %s",
             el / 60, tot_n, tot_n / max(tot_model, 1e-9), tot_n / max(tot_dec, 1e-9), len(failures), failures[:20])


if __name__ == "__main__":
    main()
