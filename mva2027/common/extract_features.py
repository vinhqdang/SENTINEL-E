#!/usr/bin/env python3
"""Shared frozen-feature extraction for the Mivia-IWDD-500 papers (CPU only).

Usage (run with -I; the repo path is inserted explicitly below):
    python3 -I /home/user/SENTINEL-E/mva2027/common/extract_features.py --meta-only
    python3 -I /home/user/SENTINEL-E/mva2027/common/extract_features.py [--splits train test] [--limit N]

Raw videos are untrusted: they are only decoded with OpenCV, never executed.
Outputs are described in README.md next to this file.
"""
import os
import sys

REPO_COMMON = "/home/user/SENTINEL-E/mva2027/common"
if REPO_COMMON not in sys.path:
    sys.path.insert(0, REPO_COMMON)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import glob
import json
import logging
import math
import time

import cv2
import numpy as np

RAW_ROOT = "/home/user/mivia_raw"
FEAT_ROOT = "/home/user/mva_feats"
META_PATH = os.path.join(REPO_COMMON, "mivia_meta.json")
LOG_PATH = "/home/user/runlogs/mva_feats.log"
SPLITS = ("train", "test")

SAMPLE_FPS = 2.0
BATCH = 16
DINO_ID = "facebook/dinov2-small"
SIGLIP_ID = "google/siglip-base-patch16-224"
IMG = 224
DINO_MEAN, DINO_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # from DINOv2 preprocessor_config.json
SIGLIP_MEAN, SIGLIP_STD = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)           # from SigLIP preprocessor_config.json
TEXT_MAX_LEN = 64

cv2.setNumThreads(1)  # torch gets the threads; OpenCV decode/resize stays single-threaded

log = logging.getLogger("mva_feats")
_MODELS = None
_TOKENIZER = None


def setup_logging():
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fh = logging.FileHandler(LOG_PATH, mode="a")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(fh)
    log.addHandler(sh)


# ---------------------------------------------------------------- metadata
def build_meta():
    """Parse label JSONs into one derived-metadata file (no frames are kept)."""
    videos = []
    for split in SPLITS:
        for lab in sorted(glob.glob(os.path.join(RAW_ROOT, split, "labels", "*.json"))):
            stem = os.path.splitext(os.path.basename(lab))[0]
            with open(lab, encoding="utf-8") as f:
                d = json.load(f)
            m = d.get("metadata") or {}
            vid_file = os.path.join(RAW_ROOT, split, "videos", stem + ".mp4")
            entry = {
                "split": split,
                "video": stem,
                "label": str(d.get("label")).strip().lower() == "true",
                "onset_s": d.get("timestamp"),
                "event_type": m.get("event_type"),
                "time_of_day": m.get("time_of_day"),
                "lighting": m.get("lighting"),
                "label_resolution": m.get("resolution"),
                "label_frame_rate": m.get("frame_rate"),
                "label_duration_s": m.get("duration"),
                "label_video_id": m.get("video_id"),
                "label_video_id_matches_file": m.get("video_id") == stem + ".mp4",
                "video_file_exists": os.path.isfile(vid_file),
            }
            cap = cv2.VideoCapture(vid_file)  # container header probe only
            if cap.isOpened():
                entry["opencv_fps"] = float(cap.get(cv2.CAP_PROP_FPS))
                entry["opencv_frame_count"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                entry["opencv_wh"] = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                                      int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
            cap.release()
            videos.append(entry)
    meta = {
        "source": RAW_ROOT,
        "n_videos": len(videos),
        "notes": "label/event fields copied from label JSON; opencv_* fields from container header probe",
        "videos": videos,
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    log.info("wrote %s (%d videos)", META_PATH, len(videos))
    return meta


# ---------------------------------------------------------------- decoding
def siglip_view(rgb):
    """Short side scaled to 224, then centre crop 224x224."""
    h, w = rgb.shape[:2]
    s = IMG / min(h, w)
    nw, nh = max(IMG, round(w * s)), max(IMG, round(h * s))
    r = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    x0, y0 = (nw - IMG) // 2, (nh - IMG) // 2
    return np.ascontiguousarray(r[y0:y0 + IMG, x0:x0 + IMG])


def sample_video(path):
    """One sequential decode pass; keep frames at 2 fps (OpenCV-reported fps)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError("OpenCV cannot open video")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 0:
        log.warning("%s: invalid OpenCV fps, falling back to 25", path)
        fps = 25.0
    full, sig, idx, ts, wh = [], [], [], [], None
    k, target, i = 0, 0, 0
    while True:
        if not cap.grab():
            break
        if i == target:
            ok, frame = cap.retrieve()
            if ok and frame is not None:
                h, w = frame.shape[:2]
                if wh is None:
                    wh = (w, h)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                full.append(cv2.resize(rgb, (IMG, IMG), interpolation=cv2.INTER_AREA))
                sig.append(siglip_view(rgb))
                idx.append(i)
                ts.append(i / fps)
            k += 1
            target = int(round(k * fps / SAMPLE_FPS))
            if target <= i:
                target = i + 1
        i += 1
    cap.release()
    if not idx:
        raise RuntimeError("no frames decoded")
    return {
        "full": np.stack(full), "sig": np.stack(sig),
        "idx": np.asarray(idx, dtype=np.int64), "t": np.asarray(ts, dtype=np.float64),
        "wh": np.asarray(wh, dtype=np.int32), "fps": fps, "n_native_frames": i,
    }


# ---------------------------------------------------------------- models
class Models:
    def __init__(self, threads):
        import torch
        from transformers import AutoModel, SiglipModel
        torch.set_num_threads(threads)
        self.torch = torch
        self.dino = AutoModel.from_pretrained(DINO_ID).eval()
        self.siglip = SiglipModel.from_pretrained(SIGLIP_ID).eval()

    def dino_batch(self, full_u8):
        torch = self.torch
        x = torch.from_numpy(full_u8).permute(0, 3, 1, 2).float().div_(255.0)
        mean = torch.tensor(DINO_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(DINO_STD).view(1, 3, 1, 1)
        x = (x - mean) / std
        with torch.inference_mode():
            out = self.dino(pixel_values=x).last_hidden_state  # (B, 1+256, 384), post-layernorm
        cls = out[:, 0]
        pt = out[:, 1:]
        b, n, c = pt.shape
        g = int(round(math.sqrt(n)))
        assert g * g == n == 256, f"unexpected patch count {n}"
        pt = pt.reshape(b, g, g, c)
        return cls.numpy().astype(np.float32), pt.numpy().astype(np.float16)

    def siglip_batch(self, sig_u8):
        torch = self.torch
        x = torch.from_numpy(sig_u8).permute(0, 3, 1, 2).float().div_(255.0)
        x = (x - 0.5) / 0.5
        with torch.inference_mode():
            out = self.siglip.get_image_features(pixel_values=x)
            feats = out.pooler_output if hasattr(out, "pooler_output") else out
            feats = torch.nn.functional.normalize(feats, dim=-1)
        return feats.numpy().astype(np.float32)


def get_models(threads=3):
    global _MODELS
    if _MODELS is None:
        _MODELS = Models(threads)
    return _MODELS


def get_tokenizer():
    global _TOKENIZER
    if _TOKENIZER is None:
        from huggingface_hub import hf_hub_download
        from transformers import PreTrainedTokenizerFast
        tj = hf_hub_download(SIGLIP_ID, "tokenizer.json")
        _TOKENIZER = PreTrainedTokenizerFast(
            tokenizer_file=tj, pad_token="</s>", unk_token="<unk>", eos_token="</s>",
            model_max_length=TEXT_MAX_LEN)
    return _TOKENIZER


def encode_text(prompts, threads=3):
    """SigLIP text embeddings, L2-normalised, shape (N, 768) float32.

    Pads to 64 tokens, as SigLIP was trained with. Shares the image model instance."""
    import torch
    if isinstance(prompts, str):
        prompts = [prompts]
    models = get_models(threads)
    tok = get_tokenizer()
    enc = tok(list(prompts), padding="max_length", truncation=True,
              max_length=TEXT_MAX_LEN, return_tensors="pt")
    with torch.inference_mode():
        out = models.siglip.get_text_features(input_ids=enc["input_ids"],
                                              attention_mask=enc["attention_mask"])
        feats = out.pooler_output if hasattr(out, "pooler_output") else out
        feats = torch.nn.functional.normalize(feats, dim=-1)
    return feats.numpy().astype(np.float32)


# ---------------------------------------------------------------- extraction
def save_npz(path, **arrays):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:  # file object: np.savez will not append .npz
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return os.path.getsize(path)


def out_paths(split, stem):
    return (os.path.join(FEAT_ROOT, "dinov2_s", split, stem + ".npz"),
            os.path.join(FEAT_ROOT, "siglip_b", split, stem + ".npz"))


def process_video(models, split, stem, path, need_dino, need_siglip):
    dino_p, sig_p = out_paths(split, stem)
    t0 = time.perf_counter()
    s = sample_video(path)
    t_dec = time.perf_counter() - t0
    n = len(s["idx"])
    t_dino = t_sig = 0.0
    cls_l, pat_l, emb_l = [], [], []
    for b in range(0, n, BATCH):
        if need_dino:
            t1 = time.perf_counter()
            c, p = models.dino_batch(s["full"][b:b + BATCH])
            t_dino += time.perf_counter() - t1
            cls_l.append(c)
            pat_l.append(p)
        if need_siglip:
            t1 = time.perf_counter()
            emb_l.append(models.siglip_batch(s["sig"][b:b + BATCH]))
            t_sig += time.perf_counter() - t1
    sizes = {}
    if need_dino:
        sizes["dino_mb"] = save_npz(dino_p, cls=np.concatenate(cls_l), patches=np.concatenate(pat_l),
                                    t=s["t"], idx=s["idx"], orig_wh=s["wh"]) / 2**20
    if need_siglip:
        sizes["siglip_mb"] = save_npz(sig_p, emb=np.concatenate(emb_l), t=s["t"], idx=s["idx"]) / 2**20
    return {"n": n, "decode_s": t_dec, "dino_s": t_dino, "siglip_s": t_sig,
            "fps": s["fps"], "native": s["n_native_frames"], "wh": s["wh"].tolist(), **sizes}


def run_extract(args):
    setup_logging()
    jobs = []
    for split in args.splits:
        for path in sorted(glob.glob(os.path.join(RAW_ROOT, split, "videos", "*.mp4"))):
            jobs.append((split, os.path.splitext(os.path.basename(path))[0], path))
    if args.limit:
        jobs = jobs[:args.limit]
    pending = []
    for split, stem, path in jobs:
        dino_p, sig_p = out_paths(split, stem)
        for p in (dino_p, sig_p):  # drop stale partial writes from an interrupted run
            if os.path.exists(p + ".tmp"):
                os.remove(p + ".tmp")
        need_d, need_s = not os.path.exists(dino_p), not os.path.exists(sig_p)
        if need_d or need_s:
            pending.append((split, stem, path, need_d, need_s))
    log.info("start: %d videos listed, %d pending, %d already complete, threads=%d",
             len(jobs), len(pending), len(jobs) - len(pending), args.threads)
    if not pending:
        return
    t_start = time.perf_counter()
    models = get_models(args.threads)
    tot = {"n": 0, "decode_s": 0.0, "dino_s": 0.0, "siglip_s": 0.0}
    failures = []
    for k, (split, stem, path, need_d, need_s) in enumerate(pending, 1):
        try:
            r = process_video(models, split, stem, path, need_d, need_s)
        except Exception as e:  # keep going; resume will retry on the next run
            failures.append(f"{split}/{stem}")
            log.error("FAILED %s/%s: %s: %s", split, stem, type(e).__name__, e)
            continue
        for key in tot:
            tot[key] += r[key]
        el = time.perf_counter() - t_start
        eta = el / k * (len(pending) - k)
        log.info("[%d/%d] %s/%s frames=%d native=%d fps=%.2f wh=%s decode=%.1fs (%.1f fr/s) "
                 "dino=%.1fs siglip=%.1fs sizes=%s eta=%.1fmin",
                 k, len(pending), split, stem, r["n"], r["native"], r["fps"], r["wh"],
                 r["decode_s"], r["n"] / max(r["decode_s"], 1e-9), r["dino_s"], r["siglip_s"],
                 {x: round(y, 3) for x, y in r.items() if x.endswith("_mb")}, eta / 60)
    el = time.perf_counter() - t_start
    n = max(tot["n"], 1)
    log.info("DONE in %.1f min: frames=%d decode %.1f fr/s | dino %.1f fr/s | siglip %.1f fr/s | failures=%d %s",
             el / 60, tot["n"], n / max(tot["decode_s"], 1e-9), n / max(tot["dino_s"], 1e-9),
             n / max(tot["siglip_s"], 1e-9), len(failures), failures[:20])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta-only", action="store_true", help="only write mivia_meta.json")
    ap.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    ap.add_argument("--limit", type=int, default=0, help="process only the first N videos (smoke test)")
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()
    if args.meta_only:
        setup_logging()
        build_meta()
        return
    run_extract(args)


if __name__ == "__main__":
    main()
