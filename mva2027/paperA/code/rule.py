"""The single persistence rule used for all Paper A representations.

Per sample t (2 fps) and cell c:
  1. novelty n(t,c) is representation-specific (see series.py); B(t,c) = n(t,c) > tau.
  2. run(t,c) = number of consecutive samples with B = 1 ending at t.
  3. persistent(t,c) = run(t,c) >= L, where L = round(P * 2) samples (P in seconds).
  4. components: 4-connected components of persistent cells at each t;
     area(t) = size of the largest component (cells). Transients never reach L, so
     they are suppressed without any detector.
  5. Video score = max_t area(t). Alarm time = first t with area(t) >= a.
     Onset estimate = first t with area(t) >= 1.
"""
import numpy as np
import cv2

FPS_SAMPLE = 2.0


def run_length_persist(B, L):
    """B: (T, C) bool. Returns persistent mask (T, C) bool."""
    T, C = B.shape
    P = np.zeros((T, C), dtype=bool)
    run = np.zeros(C, dtype=np.int32)
    for t in range(T):
        run = np.where(B[t], run + 1, 0)
        P[t] = run >= L
    return P


def largest_component(mask2d):
    """Area (cells) of the largest 4-connected component of a boolean 2-D mask."""
    m = mask2d.astype(np.uint8)
    if not m.any():
        return 0
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
    return int(stats[1:, cv2.CC_STAT_AREA].max())


def area_series(P, grid_hw):
    """P: (T, C) persistent mask. Returns (T,) int array of largest-component areas."""
    gh, gw = grid_hw
    return np.array([largest_component(P[t].reshape(gh, gw)) for t in range(P.shape[0])], dtype=np.int32)


def first_at_least(values, t_sec, thr):
    """First time (seconds) at which values >= thr; np.nan if never."""
    hit = np.nonzero(values >= thr)[0]
    return float(t_sec[hit[0]]) if hit.size else np.nan
