# Paper A: persistent change on Mivia-IWDD-500 (results)

Code: `/home/user/SENTINEL-E/mva2027/paperA/code/` (`pixel_feats.py`, `series.py`, `rule.py`, `evaluate.py`, `throughput.py`, `figs.py`).
Per-video caches: `/home/user/mva_cache/paperA/` (not in the repo).

## Protocol

- Data: 400 train videos (200 pos / 200 neg), 100 test videos (50 pos: 25 static, 25 dynamic; 50 neg). Onset in whole seconds from the label JSON. Test has only 5 night positives (all static) and 5 night negatives, so day/night subgroups are tiny.
- Sampling: 2 fps (native index from the DINOv2 npz). Persistence rule and grids are identical for all representations.
- Rule (`rule.py`): novelty B(t,c) = n(t,c) > tau; run length of consecutive B; persistent if run >= L = 2P samples; area(t) = largest 4-connected persistent component (cells); video score = max_t area(t); alarm = first t with area(t) >= a; onset estimate = first t with area >= 1.
- DINOv2 (16x16 patches): n = 1 - cosine(patch, reference). Reference = EMA(alpha) of the patch feature, initialised at the first sample and updated only where the cell is not novel (frozen while novel).
- CLS baseline: same rule on the single CLS token (one cell, no spatial component). Score = max_t of the P-window minimum of novelty, so AUC is continuous.
- Pixels (MOG2, 320x180, 5x5 blocks, 36x64 grid): three MOG2 models (detectShadows off), learning rates 0.002 (L1), 0.010 (L2) and 0.100 (S) per sample. Novelty = fraction of foreground pixels in the block. Mode "only" uses the long model alone. Mode "nS" uses long foreground AND NOT short foreground. The first sample is never novel (MOG2 marks the whole first frame as foreground).
- Grids (all fixed before any test scoring, see the caveat below):
  - DINO: tau in {0.05, 0.10, 0.20, 0.35}, alpha in {0.02, 0.10}, P in {0.5, 1, 2, 4, 6} s, a in {2, 4, 8, 16} patches.
  - Pixel: long in {L1, L2}, mode in {only, nS}, tau in {0.3, 0.6}, P as above, a in {20, 40, 80, 160} blocks.
  - CLS: tau in {0.01, 0.03, 0.08, 0.15}, alpha in {0.02, 0.10}, P as above.
  - "No persistence" ablations: the same grids restricted to P = 0.5 s (one sample).
- Selection: 5-fold StratifiedKFold (shuffle, seed 0) on the 400 training videos, stratified by {neg, static, dynamic}. The meta file has no group field, so no grouping was possible. The rule has no fitted parameters, so the CV reports held-out variability of each config. The chosen config maximises the mean held-out timed F1. The full log is in `cv_selection_log.json`.
- Test: each frozen config is scored once on the 100 test videos.

## Metric definitions

- Timed (primary, design): a positive video is a TP iff its first alarm is at or after onset - 2 s. A positive whose first alarm is earlier than onset - 2 s counts as FP (early alarm) and FN (event missed). A negative with any alarm is FP. A positive with no alarm is FN. Precision = TP / alarms, recall = TP / positives, accuracy = (TP + TN) / 100.
- Untimed: predicted positive = any alarm.
- Contest-style (WACVW 2026 overview, Bouwmans et al., section 5): TP iff g - 5 <= p <= g + 10, with p = first alarm and g = onset. Outside the window counts as FP and FN. D = mean |p - g| over contest TPs, Dnorm = max(0, 1 - D/10). The overview's PFR and MEM terms are not reported (CPU, not GPU).
- Signed delay (design): alarm - onset over timed TPs, median and IQR.
- CIs: precision, recall and accuracy use Clopper-Pearson 95%. F1 and AUC use a video-level bootstrap (2000 resamples, seed 0).
- Caveat on comparability: the contest's private test set is not this public test split. Contest numbers are context only.

## Headline test results (frozen configs, 100 test videos)

| Method | Config (tau, alpha / mode, P, a) | CV F1 (train, 5-fold) | Timed P [95% CI] | Timed R [95% CI] | Timed F1 [boot 95%] | Acc | AUC [boot 95%] | Untimed F1 | Contest F1 | Median signed delay [IQR] (s) | Dnorm |
|---|---|---|---|---|---|---|---|---|---|---|---|
| DINOv2 patch persistence | tau 0.05, alpha 0.02, P 6 s, a 2 | 0.376 | 0.272 [0.184, 0.374] | 0.500 [0.355, 0.645] | 0.352 [0.25, 0.46] | 0.290 | 0.424 [0.31, 0.54] | 0.648 | 0.465 | 2.0 [0.99, 3.0] | 0.753 |
| Pixel MOG2 persistence | L1, only, tau 0.3, P 6 s, a 20 | 0.359 | 0.305 [0.208, 0.416] | 0.500 [0.355, 0.645] | 0.379 [0.27, 0.49] | 0.360 | 0.421 [0.31, 0.54] | 0.652 | 0.485 | 2.48 [1.0, 3.5] | 0.719 |
| CLS-only novelty + persistence (no spatial part) | tau 0.03, alpha 0.02, P 6 s | 0.395 | 0.299 [0.193, 0.423] | 0.400 [0.264, 0.548] | 0.342 [0.22, 0.46] | 0.360 | 0.466 [0.35, 0.58] | 0.564 | 0.376 | 2.0 [0.88, 3.1] | 0.725 |
| DINOv2, no persistence (P = 0.5 s) | tau 0.35, alpha 0.10, a 8 | 0.212 | 0.169 [0.098, 0.263] | 0.300 [0.179, 0.446] | 0.216 [0.12, 0.31] | 0.190 | 0.352 [0.25, 0.47] | 0.619 | 0.388 | 3.0 [-1.24, 5.25] | 0.669 |
| Pixel, no persistence (P = 0.5 s) | L1, nS, tau 0.6, a 80 | 0.261 | 0.222 [0.133, 0.336] | 0.320 [0.195, 0.467] | 0.262 [0.16, 0.37] | 0.310 | 0.440 [0.32, 0.55] | 0.607 | 0.393 | 0.25 [-0.5, 1.64] | 0.783 |
| CLS, no persistence (P = 0.5 s) | tau 0.08, alpha 0.02 | 0.234 | 0.210 [0.117, 0.332] | 0.260 [0.146, 0.403] | 0.232 [0.13, 0.34] | 0.310 | 0.469 [0.36, 0.59] | 0.536 | 0.339 | 0.0 [-1.5, 7.0] | 0.767 |

Counts (TP/FP/FN/TN, timed): DINO 25/67/25/4 (early alarms 21); pixel 25/57/25/11 (early 18); CLS 20/47/30/16 (early 13).

## Subgroups (test; negatives are included in each subgroup)

| Method | Static: R / F1 / AUC | Dynamic: R / F1 / AUC | Day: R / F1 / AUC | Night (5+5): R / F1 / AUC |
|---|---|---|---|---|
| DINO persist | 0.44 / 0.23 / 0.49 | 0.56 / 0.30 / 0.36 | 0.49 / 0.35 / 0.43 | 0.60 / 0.40 / 0.44 |
| Pixel persist | 0.48 / 0.28 / 0.47 | 0.52 / 0.31 / 0.37 | 0.47 / 0.36 / 0.44 | 0.80 / 0.57 / 0.20 |
| CLS persist | 0.28 / 0.18 / 0.50 | 0.52 / 0.35 / 0.43 | 0.40 / 0.35 / 0.48 | 0.40 / 0.29 / 0.32 |

Full per-subgroup counts, CIs and delays are in `test_results.json`. Night AUC uses 5 positives and 5 negatives, so it is not interpretable.

## Interpretation

- No representation separates test positives from the hard negatives (bag carrying, pickers, garbage trucks) in AUC terms. All AUCs are 0.35-0.47, and every CI contains 0.5. Timed F1 values (0.22-0.38) are low, and the differences among the three persistence methods (0.34-0.38) are far inside the CIs (n = 100).
- Persistence helps the timed F1 of DINO (0.22 to 0.35) and pixels (0.26 to 0.38). Untimed F1 also rises slightly with persistence (DINO 0.619 to 0.648, pixel 0.607 to 0.652, CLS 0.536 to 0.564). Persistence mainly trades alarm earliness for fewer early alarms. Most timed errors are early alarms: 21 of the 50 DINO positives alarm before onset - 2 s (pixel 18, CLS 13).
- The spatial part does not show a clear gain. CLS-only with persistence (timed F1 0.34, AUC 0.47) is about as good as DINO patches (0.35, 0.42). The pixel representation is nominally best (0.38), but with CIs that overlap entirely. We cannot attribute a benefit to the spatial component.
- Static vs dynamic and day vs night: no subgroup is reliably different. Night is 5 + 5 videos.
- Localisation: no bounding boxes exist, so the maps in `figs/` are qualitative only.

## Caveats and disclosures

1. Grid boundary: the CV optimum sits at grid edges for all persistence methods (P = 6 s, the largest value; the smallest tau; the smallest area threshold for pixels). A wider grid may change the picture. The grid was not extended after any test output was seen.
2. Test-set leakage in debug run: before the pixel features existed, I ran `evaluate.py --reps dino cls` as a sanity check. Its output printed TEST numbers for the DINO and CLS configs. The grid was not changed in response. Those debug outputs were deleted. The reported numbers come from the final run of the same code.
3. Pixel "freezing": MOG2 has no per-pixel freeze. The slow long-rate model (0.002 / 0.010 per sample) stands in for the frozen reference. The DINO reference uses the freeze-where-novel rule described above.
4. Contest comparability: the contest overview's private test set is not known to be this public test set. Contest numbers are not comparable.
5. Timing: features were pre-extracted. The 2 s tolerance is the design's; the contest's [g-5, g+10] window is reported alongside it.

## Throughput (`throughput.json`, CPU, decoding excluded)

- Rule alone: DINO persistence about 2,900 frames/s; pixel persistence about 22,000 frames/s (single thread, preloaded features; the time is dominated by the connected-component pass).
- Pixel MOG2 (three models at 320x180): about 120 sampled frames/s.
- DINOv2-S feature extraction (from `runlogs/mva_feats.log`): about 22 frames/s. SigLIP-B: about 8 frames/s. The DINO pipeline is therefore bounded by the ViT forward pass, not by the rule.

## Files

- `chosen_config.json`: frozen configs (CV-selected on training data) and protocol.
- `cv_selection_log.json`: all candidate configs with CV fold F1 (top 300 per representation).
- `test_results.json`: overall and subgroup test metrics, CIs, per-video test predictions for the frozen configs.
- `throughput.json`: FPS measurements.
- `figs/`: four qualitative figures (`pos_static_day.png`, `pos_dynamic_day.png`, `pos_static_night.png`, `neg_highest_score.png`), each showing frame, DINO persistent patches, and pixel persistent blocks at the time of maximum persistent area. `figs_index.json` lists the frame times.

<!-- event-section:start -->

## Event-sensitive evaluation (test, frozen configs)

Generated by `code/event_eval.py` from the frozen configs in `chosen_config.json`; no re-tuning. Per-frame score: persistent area (DINOv2, pixels) or persistent novelty (CLS). Definitions follow `paperB/results/audit/AUDIT.md`. Onset AUC: 38 test positives with onset >= 4 s, bootstrap CI over videos. Base-ref: max_t s - mean(s, t < 2 s). Disjoint: 69 test videos (40 pos / 29 neg) with scene similarity <= 0.9 to all training videos. Timed F1 is the paper's 2 s tolerance (CI: video bootstrap). Contest F1 uses the window [g - 5, g + 10]. Audit rows: LP-SigLIP, first-frame DINOv2 and delta SigLIP at k = 200 per class (all 400 training videos, 10 draws; mean over draws; they are supervised references, and their F1 is the audit's protocol video F1 at a train-selected threshold).

| Method | Video AUC [95% CI] | Onset AUC [CI] | Base-ref AUC | Disjoint AUC [CI] | Timed F1 [CI] | Disjoint timed F1 [CI] | Contest F1 |
|---|---|---|---|---|---|---|---|
| DINOv2 patch persistence | 0.424 [0.31, 0.54] | 0.902 [0.85, 0.95] | 0.424 | 0.362 [0.22, 0.50] | 0.352 [0.25, 0.46] | 0.455 [0.32, 0.58] | 0.465 |
| Pixel MOG2 persistence | 0.421 [0.31, 0.54] | 0.863 [0.80, 0.92] | 0.421 | 0.346 [0.22, 0.49] | 0.379 [0.27, 0.49] | 0.454 [0.32, 0.58] | 0.485 |
| CLS persistence | 0.466 [0.35, 0.58] | 0.889 [0.83, 0.94] | 0.466 | 0.445 [0.31, 0.58] | 0.342 [0.22, 0.46] | 0.364 [0.22, 0.50] | 0.376 |
| DINOv2, no persistence | 0.352 [0.25, 0.47] | 0.666 [0.60, 0.74] | 0.339 | 0.323 [0.20, 0.46] | 0.216 [0.12, 0.31] | 0.235 [0.13, 0.35] | 0.388 |
| Pixel, no persistence | 0.440 [0.32, 0.55] | 0.790 [0.71, 0.86] | 0.427 | 0.349 [0.23, 0.50] | 0.262 [0.16, 0.37] | 0.323 [0.20, 0.45] | 0.393 |
| CLS, no persistence | 0.469 [0.36, 0.59] | 0.640 [0.56, 0.72] | 0.470 | 0.473 [0.33, 0.61] | 0.232 [0.13, 0.34] | 0.214 [0.10, 0.34] | 0.339 |
| LP-SigLIP k=200 (supervised) (audit) | 0.942 | 0.616 [0.51, 0.71] | 0.496 | 0.924 | 0.200 | 0.235 | n/a |
| First-frame DINOv2 k=200 (supervised) (audit) | 0.892 | 0.541 [0.45, 0.63] | 0.509 | 0.856 | 0.119 | 0.142 | n/a |
| Delta SigLIP k=200 (supervised) (audit) | 0.621 | 0.797 [0.70, 0.88] | 0.668 | 0.612 | 0.427 | 0.393 | n/a |

Disjoint subset: persistence rows use 40 positives and 29 negatives. Full JSON: `event_metrics.json`.

<!-- event-section:end -->

<!-- trend-controls:start -->

## Trend-robust controls

Generated by `code/null_controls.py` (JSON: `null_controls.json`). Test split only (100 videos: 50 pos, 50 neg). Score series are the per-frame series of each arm at 2 fps (persistent area, or persistent novelty for CLS), with the frozen configs of `chosen_config.json`. Null rules are chosen on the 400 training videos only: fixed-time t0 on a 0.5 s grid (alarm = first sampled frame whose nominal time >= t0; the reported alarm time is that sample's timestamp), random-score theta on a 0.01 grid, both by timed F1 (first maximiser). M1 = contrastive onset AUC with pseudo-onsets for negatives (20 per negative, seed 0, drawn from train onsets >= 4 s and <= duration - 1 s); M2 = time-matched AUC over 1-s elapsed-time bins, weighted by positive frames; M3 = paired bootstrap difference of timed F1 (2000 video resamples). Delta OAUC and M3 CIs are 95% percentile intervals from 2000 resamples (M1: positives and negatives resampled independently). A null is beaten when its CI excludes the null value: Delta OAUC = 0 (ramp, random), M2 = 0.5 (chance; the ramp row also gives its own M2 value, and 'vs ramp value' compares a CI with that point), dF1 = 0 (fixed-time alarm).

Pseudo-onset pool: 156 train positives with onset >= 4 s. Negatives with no admissible pseudo-onset: 2. Eligible test positives (onset >= 4 s): 38.

### Table A1. Onset AUC (M1) and time-matched AUC (M2)

| Row | OAUC_pos [95% CI] | OAUC_neg [95% CI] | Delta OAUC [95% CI] | M2 AUC [95% CI] |
|---|---|---|---|---|
| Fixed-time alarm (N0 i) | n/a | n/a | n/a | n/a |
| Time ramp s(t)=t (N0 ii) | 1.000 [1.00, 1.00] | 1.000 [1.00, 1.00] | 0.000 [0.00, 0.00] | 0.503 [0.50, 0.51] |
| Random score U(0,1) (N0 iii) | 0.503 [0.45, 0.56] | 0.484 [0.45, 0.52] | 0.020 [-0.04, 0.08] | 0.497 [0.48, 0.52] |
| DINOv2 patch persistence | 0.902 [0.85, 0.95] | 0.896 [0.86, 0.92] | 0.006 [-0.05, 0.06] | 0.380 [0.27, 0.51] |
| Pixel MOG2 persistence | 0.863 [0.80, 0.92] | 0.885 [0.85, 0.91] | -0.023 [-0.09, 0.04] | 0.402 [0.29, 0.53] |
| CLS persistence | 0.889 [0.83, 0.94] | 0.893 [0.86, 0.92] | -0.004 [-0.07, 0.06] | 0.424 [0.31, 0.56] |
| DINOv2, no persistence | 0.666 [0.60, 0.74] | 0.656 [0.59, 0.72] | 0.010 [-0.09, 0.11] | 0.337 [0.22, 0.47] |
| Pixel, no persistence | 0.790 [0.71, 0.86] | 0.816 [0.77, 0.86] | -0.026 [-0.12, 0.06] | 0.407 [0.29, 0.54] |
| CLS, no persistence | 0.640 [0.56, 0.72] | 0.667 [0.59, 0.74] | -0.027 [-0.14, 0.08] | 0.426 [0.31, 0.56] |

### Table A2. Timed and contest-window F1 with the paired difference to the fixed-time alarm (M3)

| Row | Timed F1 | Timed P | Timed R | Contest F1 | dF1 vs fixed-time [95% CI] |
|---|---|---|---|---|---|
| Fixed-time alarm (N0 i) | 0.388 | 0.303 | 0.540 | 0.475 | 0.000 [0.00, 0.00] |
| Time ramp s(t)=t (N0 ii) | 0.388 | 0.303 | 0.540 | 0.475 | 0.000 [0.00, 0.00] |
| Random score U(0,1) (N0 iii) | 0.330 | 0.305 | 0.360 | 0.385 | -0.058 [-0.19, 0.07] |
| DINOv2 patch persistence | 0.352 | 0.272 | 0.500 | 0.465 | -0.036 [-0.09, 0.01] |
| Pixel MOG2 persistence | 0.379 | 0.305 | 0.500 | 0.485 | -0.010 [-0.09, 0.06] |
| CLS persistence | 0.342 | 0.299 | 0.400 | 0.376 | -0.047 [-0.16, 0.06] |
| DINOv2, no persistence | 0.216 | 0.169 | 0.300 | 0.388 | -0.173 [-0.30, -0.05] |
| Pixel, no persistence | 0.262 | 0.222 | 0.320 | 0.393 | -0.126 [-0.25, -0.01] |
| CLS, no persistence | 0.232 | 0.210 | 0.260 | 0.339 | -0.156 [-0.31, 0.00] |

Fixed-time alarm: t0 = 7.0 s (train timed F1 0.383). Ramp rows coincide with the fixed-time rule by construction (same train-selected t0). Random score: theta = 0.97 (train timed F1 0.315).

### Table A2b. Where the alarms fall (descriptive, test)

| Row | Share of alarms in [P, P+0.25] s | Share with no alarm | Median alarm time (s) |
|---|---|---|---|
| DINOv2 patch persistence | 0.71 | 0.08 | 6.00 |
| Pixel MOG2 persistence | 0.49 | 0.18 | 6.00 |
| CLS persistence | 0.29 | 0.33 | 6.01 |
| DINOv2, no persistence | 0.16 | 0.11 | 1.00 |
| Pixel, no persistence | 0.00 | 0.28 | 2.00 |
| CLS, no persistence | 0.05 | 0.38 | 2.00 |

Persistence rows with P = 6 s: the first persistent area of 2 or more cells (DINOv2) appears at P for most videos, because novelty is measured against the first frame and the run-length rule fires after L samples from the start of the video. The alarm is then effectively a fixed-time alarm at P.

### Table A3. Persistence minus no-persistence (M3, paired bootstrap)

| Representation | Persistence row | No-persistence row | dF1 [95% CI] |
|---|---|---|---|
| DINOv2 | dino_persist | dino_no_persistence | 0.136 [0.01, 0.26] |
| Pixel | pixel_persist | pixel_no_persistence | 0.116 [0.00, 0.23] |
| CLS | cls_persist | cls_no_persistence | 0.110 [-0.03, 0.26] |

### Table A4. Hyper-parameters that differ between each persistence row and its no-persistence row

| Representation | Differing hyper-parameters (persistence / no persistence) | Identical |
|---|---|---|
| dino | L: 12 / 1; P: 6.0 / 0.5; alpha: 0.02 / 0.1; tau: 0.05 / 0.35; a (alarm threshold): 2 / 8 | rep |
| pix | L: 12 / 1; P: 6.0 / 0.5; mode: only / nS; tau: 0.3 / 0.6; a (alarm threshold): 20 / 80 | rep, long |
| cls | L: 12 / 1; P: 6.0 / 0.5; tau: 0.03 / 0.08 | rep, alpha |

### Which methods beat the nulls (CI excludes the null value)

- Time ramp s(t)=t (N0 ii): M1 vs ramp: not separated from 0; M2 vs chance 0.5: not separated from 0.5; M2 vs ramp value: not separated from ramp point 0.503; M3 vs fixed-time: not separated from 0.
- Random score U(0,1) (N0 iii): M1 vs ramp: not separated from 0; M2 vs chance 0.5: not separated from 0.5; M2 vs ramp value: not separated from ramp point 0.503; M3 vs fixed-time: not separated from 0.
- DINOv2 patch persistence: M1 vs ramp: not separated from 0; M2 vs chance 0.5: not separated from 0.5; M2 vs ramp value: not separated from ramp point 0.503; M3 vs fixed-time: not separated from 0.
- Pixel MOG2 persistence: M1 vs ramp: not separated from 0; M2 vs chance 0.5: not separated from 0.5; M2 vs ramp value: not separated from ramp point 0.503; M3 vs fixed-time: not separated from 0.
- CLS persistence: M1 vs ramp: not separated from 0; M2 vs chance 0.5: not separated from 0.5; M2 vs ramp value: not separated from ramp point 0.503; M3 vs fixed-time: not separated from 0.
- DINOv2, no persistence: M1 vs ramp: not separated from 0; M2 vs chance 0.5: below null (CI excludes 0.5); M2 vs ramp value: below ramp (CI upper bound < ramp point 0.503); M3 vs fixed-time: below null (CI excludes 0).
- Pixel, no persistence: M1 vs ramp: not separated from 0; M2 vs chance 0.5: not separated from 0.5; M2 vs ramp value: not separated from ramp point 0.503; M3 vs fixed-time: below null (CI excludes 0).
- CLS, no persistence: M1 vs ramp: not separated from 0; M2 vs chance 0.5: not separated from 0.5; M2 vs ramp value: not separated from ramp point 0.503; M3 vs fixed-time: not separated from 0.

<!-- trend-controls:end -->
