#!/usr/bin/env python3
"""CORE: pool DINOv2-S patch tokens (16x16x384, float16) to 8x8 cells (2x2 average) once, and cache.

Run: python3 -I /home/user/SENTINEL-E/mva2027/paperA/code/core_cache.py [--limit N]
Output: /home/user/mva_cache/paperA/core/<split>/<video>.npz with keys
  cells (T, 64, 384) float16, cell index = row * 8 + col; t (T,) float64 (seconds, 2 fps).
Writes are atomic (tmp file + os.replace); existing files are skipped (resume).
"""
import os
import sys
import json
import time

import numpy as np

FEAT = "/home/user/mva_feats/dinov2_s"
CACHE = "/home/user/mva_cache/paperA/core"
META = "/home/user/SENTINEL-E/mva2027/common/mivia_meta.json"


def pool_cells(patches):
    """(T,16,16,384) float16 -> (T,64,384) float16 by 2x2 average pooling, computed in float32."""
    x = patches.astype(np.float32)
    T = x.shape[0]
    x = x.reshape(T, 8, 2, 8, 2, 384).mean(axis=(2, 4))
    return x.reshape(T, 64, 384).astype(np.float16)


def main():
    limit = None
    if "--limit" in sys.argv:
        limit = int(sys.argv[sys.argv.index("--limit") + 1])
    vids = json.load(open(META, encoding="utf-8"))["videos"]
    if limit:
        vids = vids[:limit]
    n_done = n_new = 0
    t0 = time.time()
    for v in vids:
        out_dir = os.path.join(CACHE, v["split"])
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, v["video"] + ".npz")
        if os.path.exists(out):
            n_done += 1
            continue
        z = np.load(os.path.join(FEAT, v["split"], v["video"] + ".npz"))
        cells = pool_cells(z["patches"])
        t = z["t"].astype(np.float64)
        assert cells.shape[0] == t.shape[0]
        tmp = out[:-4] + ".tmp.npz"
        np.savez(tmp, cells=cells, t=t)
        os.replace(tmp, out)
        n_new += 1
    print(f"cached: {n_new} new, {n_done} existing, {time.time() - t0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
