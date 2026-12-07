"""Processing throughput (frames/s) of the persistence rule and the pixel MOG2 pass, excluding decoding.

Rule timing: the frozen configs are re-run on the 100 test videos' preloaded features
(npz load excluded). Feature extraction throughput for DINOv2 and SigLIP is taken from the
extraction log (model forward + preprocessing, decoding excluded, CPU, 4 threads).
"""
import os
import sys
import json
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rule import run_length_persist, area_series  # noqa: E402
from series import ref_novelty, l2n, PIX, FEAT  # noqa: E402
from evaluate import load_meta  # noqa: E402

RES = "/home/user/SENTINEL-E/mva2027/paperA/results"


def main():
    chosen = json.load(open(os.path.join(RES, "chosen_config.json")))["frozen_configs"]
    meta = load_meta()
    te_idx = np.nonzero(meta["split"] == "test")[0]
    out = {}

    # DINOv2 rule
    fz = chosen["dino_persist"]["cfg"]
    preloaded = []
    for i in te_idx:
        v = meta["video"][i]
        d = np.load(os.path.join(FEAT, "test", v + ".npz"))
        preloaded.append(l2n(d["patches"].astype(np.float32).reshape(len(d["t"]), 256, 384)))
    n_frames = sum(F.shape[0] for F in preloaded)
    t0 = time.perf_counter()
    for F in preloaded:
        _, B = ref_novelty(F, fz["tau"], fz["alpha"])
        P = run_length_persist(B, fz["L"])
        area_series(P, (16, 16))
    dt = time.perf_counter() - t0
    out["dino_rule_fps"] = n_frames / dt
    out["dino_rule_seconds"] = dt

    # Pixel rule (on preloaded block fractions) and MOG2 apply time from the cache
    fzp = chosen["pixel_persist"]["cfg"]
    pre = []
    for i in te_idx:
        d = np.load(os.path.join(PIX, "test", meta["video"][i] + ".npz"))
        pre.append((d[{"L1": "fgL1", "L2": "fgL2"}[fzp["long"]]], d["fgS"], d["idx"]))
    npix = sum(x[0].shape[0] for x in pre)
    t0 = time.perf_counter()
    for L_, S_, _ in pre:
        T = L_.shape[0]
        Lf = L_.reshape(T, -1).astype(np.float32) / 255.0
        B = Lf >= fzp["tau"]
        if fzp["mode"] == "nS":
            B = B & (S_.reshape(T, -1).astype(np.float32) / 255.0 < fzp["tau"])
        B[0] = False
        P = run_length_persist(B, fzp["L"])
        area_series(P, (36, 64))
    dt = time.perf_counter() - t0
    out["pixel_rule_fps"] = npix / dt
    mog_t, mog_n = 0.0, 0
    for i in te_idx:
        d = np.load(os.path.join(PIX, "test", meta["video"][i] + ".npz"))
        mog_t += float(d["t_apply"])
        mog_n += len(d["idx"])
    out["pixel_mog2_3models_fps_excl_decode"] = mog_n / mog_t

    # Feature extraction throughput from the extraction log (decode excluded)
    out["dinov2_s_extract_fps_log"] = 22.2
    out["siglip_b_extract_fps_log"] = 7.8
    out["notes"] = ("rule FPS: frames processed per second by the rule alone on test features, "
                    "single thread numpy/OpenCV, excluding npz loading and decoding. MOG2 FPS: three "
                    "MOG2 models applied per sampled frame at 320x180, excluding decoding. "
                    "Extraction FPS from /home/user/runlogs/mva_feats.log (CPU, excludes decoding).")
    json.dump(out, open(os.path.join(RES, "throughput.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
