#!/usr/bin/env python3
"""Trend-robust controls for the event-sensitive metrics (Paper A, and shared core for Paper B).

Run: python3 -I /home/user/SENTINEL-E/mva2027/paperA/code/null_controls.py

Null scores and rules (all thresholds chosen on the 400 training videos only, by timed F1):
  N0(i)  fixed-time alarm: alarm at t0 on every video (no alarm if the video ends before t0);
         t0 on a 0.5 s grid, first maximiser on train.
  N0(ii) time-ramp: score s(t) = t, alarm = first t with s >= theta; theta on the same 0.5 s grid.
         Coincides with N0(i) by construction (same rule, same selection).
  N0(iii) random: s(t) ~ U(0,1) i.i.d. per frame, rng seed 0 (train videos first, then test, in
         metadata order); alarm = first t with s >= theta, theta on a 0.01 grid in [0, 1].
Metrics (test; per-frame series s(t) at 2 fps as used by each arm):
  M1 contrastive onset AUC. OAUC_pos: mean over test positives with onset >= 4 s of the within-video
     AUC (frames t >= onset vs t < onset - 2 s). OAUC_neg: per test negative, the same statistic at 20
     pseudo-onsets drawn (seed 0) from TRAIN positive onsets >= 4 s and restricted to pseudo-onset
     <= video duration - 1 s (sampled without replacement when the admissible pool has >= 20 values,
     with replacement otherwise); averaged per video, then over videos. Delta = OAUC_pos - OAUC_neg.
     95% bootstrap CI: positives and negatives resampled independently, 2000 resamples.
  M2 time-matched AUC (elapsed time on the nominal 2-fps grid, round(2t)/2). Frames: all frames of test positives with t >= onset (label 1) and all frames of
     test negatives (label 0). For each 1-s bin [k, k+1) of video time t, AUC over all
     positive-frame / negative-frame pairs in that bin (ties count 1/2); bins need >= 1 positive and
     >= 1 negative frame; bins averaged with weight = number of positive frames. 95% bootstrap CI over
     videos (2000 resamples, whole videos resampled with replacement).
  M3 timed F1 minus the fixed-time alarm F1 (protocol: TP if alarm >= onset - 2 s), paired bootstrap
     over videos (2000 resamples, same resample for both alarms). For Paper A also persistence minus
     no-persistence per representation.
Outputs are written by the callers (this module provides the shared core).
"""
import os
import sys
import json

PA_CODE = "/home/user/SENTINEL-E/mva2027/paperA/code"
PB_CODE = "/home/user/SENTINEL-E/mva2027/paperB/code"
PA_RES = "/home/user/SENTINEL-E/mva2027/paperA/results"
META = "/home/user/SENTINEL-E/mva2027/common/mivia_meta.json"
for _p in (PA_CODE, PB_CODE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import lib as L  # noqa: E402

TOL = 2.0
MIN_ONSET = 4.0
N_BOOT = 2000
SEED = 0
N_PSEUDO = 20
FIXED_STEP = 0.5
RANDOM_GRID = np.round(np.arange(0.0, 1.0 + 1e-9, 0.01), 4)
MARK_START = "<!-- trend-controls:start -->"
MARK_END = "<!-- trend-controls:end -->"


# ------------------------------------------------------------------ alarms and protocol F1
def nominal(t):
    """Elapsed time on the nominal 2-fps grid. Sample timestamps jitter by up to 0.06 s; the jitter alone
    orders frames that share a nominal slot, so elapsed time (ramp score, M2 bins) uses the grid value."""
    return np.round(2.0 * np.asarray(t, float)) / 2.0


def first_cross(t, s, thr):
    """Time of the first sample with s >= thr (NaN if none)."""
    idx = np.flatnonzero(s >= thr)
    return float(t[idx[0]]) if idx.size else np.nan


def f1_stats(alarm, lab, onset):
    """Protocol timed F1 (TP if positive with alarm >= onset - 2 s), plus contest-window F1.
    Works on arrays whose last axis is the video axis; lab and onset broadcast to alarm's shape.
    Negatives must carry onset 0 (they are never timely)."""
    alarm = np.asarray(alarm, float)
    shp = alarm.shape
    lab = np.broadcast_to(np.asarray(lab, bool), shp)
    on = np.broadcast_to(np.asarray(onset, float), shp)
    has = np.isfinite(alarm)
    timely = has & lab & (alarm >= on - TOL)
    TP = timely.sum(-1)
    FP = (has & ~lab).sum(-1) + (has & lab & ~timely).sum(-1)
    npos = lab.sum(-1)
    FN = npos - TP
    inw = has & lab & (alarm >= on - 5.0) & (alarm <= on + 10.0)
    TPc = inw.sum(-1)
    FPc = (has & ~lab).sum(-1) + (has & lab & ~inw).sum(-1)
    FNc = npos - TPc
    P = TP / np.maximum(TP + FP, 1)
    R = TP / np.maximum(npos, 1)
    F1 = 2 * TP / np.maximum(2 * TP + FP + FN, 1)
    F1c = 2 * TPc / np.maximum(2 * TPc + FPc + FNc, 1)
    return dict(f1=F1.astype(float), precision=P.astype(float), recall=R.astype(float),
                tp=TP, fp=FP, fn=FN, contest_f1=F1c.astype(float))


def alarms_for(times, scores, thr):
    return np.array([first_cross(t, s, thr) for t, s in zip(times, scores)], float)


def select_threshold(times_tr, scores_tr, lab_tr, ons_tr, grid):
    """Train-only choice: first maximiser of timed F1 over the grid."""
    best_th, best_f = None, -1.0
    for th in grid:
        f = float(f1_stats(alarms_for(times_tr, scores_tr, th), lab_tr, ons_tr)["f1"])
        if f > best_f + 1e-15:
            best_th, best_f = float(th), f
    return best_th, best_f


def fixed_grid(times_tr):
    tmax = max(float(t[-1]) for t in times_tr)
    return np.arange(0.0, tmax + FIXED_STEP + 1e-9, FIXED_STEP)


def random_series(times_tr, times_te, seed=SEED):
    rng = np.random.default_rng(seed)
    tr = [rng.random(len(t)) for t in times_tr]
    te = [rng.random(len(t)) for t in times_te]
    return tr, te


def null_arms(times_tr, lab_tr, ons_tr, times_te):
    """Train-selected N0 rules applied to the test videos. Returns dict of arms."""
    out = {}
    nom_tr = [nominal(t) for t in times_tr]
    nom_te = [nominal(t) for t in times_te]
    th_f, f_tr = select_threshold(times_tr, nom_tr, lab_tr, ons_tr, fixed_grid(nom_tr))
    out["fixed"] = dict(theta=th_f, train_f1=f_tr, alarm=alarms_for(times_te, nom_te, th_f), scores=None)
    th_r, r_tr = select_threshold(times_tr, nom_tr, lab_tr, ons_tr, fixed_grid(nom_tr))
    out["ramp"] = dict(theta=th_r, train_f1=r_tr, alarm=alarms_for(times_te, nom_te, th_r), scores=nom_te)
    u_tr, u_te = random_series(times_tr, times_te)
    th_u, u_f = select_threshold(times_tr, u_tr, lab_tr, ons_tr, RANDOM_GRID)
    out["random"] = dict(theta=th_u, train_f1=u_f, alarm=alarms_for(times_te, u_te, th_u), scores=u_te)
    return out


# ------------------------------------------------------------------ M1 contrastive onset AUC
def onset_auc_pos(t, s, on):
    """Within-video AUC: frames t >= onset (pos) vs t < onset - 2 s (neg)."""
    pos = t >= on
    neg = t < on - TOL
    m = pos | neg
    if not (pos[m].any() and neg[m].any()):
        return np.nan
    return L.auc(s[m], pos[m])


def pseudo_onsets(train_pos_onsets, dur_te, lab_te, seed=SEED):
    """Per test negative (dict keyed by test position): N_PSEUDO pseudo-onsets from the train pool
    (onset >= 4 s), restricted to pseudo-onset <= duration - 1 s."""
    pool = np.asarray([o for o in train_pos_onsets if o >= MIN_ONSET], float)
    rng = np.random.default_rng(seed)
    out = {}
    for j in range(len(lab_te)):
        if lab_te[j]:
            continue
        adm = pool[pool <= dur_te[j] - 1.0]
        if adm.size == 0:
            out[j] = np.array([], float)
            continue
        out[j] = rng.choice(adm, size=N_PSEUDO, replace=adm.size < N_PSEUDO)
    return out


def m1_vals(times, scores, lab, ons, pseudo):
    """Per-video onset-AUC values for one draw: eligible positives -> pos AUC; negatives -> mean over pseudo-onsets."""
    V = len(times)
    vals = np.full(V, np.nan)
    for j in range(V):
        if lab[j]:
            if ons[j] >= MIN_ONSET:
                vals[j] = onset_auc_pos(times[j], scores[j], ons[j])
        elif pseudo[j].size:
            a = np.array([onset_auc_pos(times[j], scores[j], o) for o in pseudo[j]], float)
            a = a[np.isfinite(a)]
            if a.size:
                vals[j] = a.mean()
    return vals


def m1_summary(vals, lab, ons):
    """vals: (D, V) per-draw per-video values; averaged over draws first (nan-aware)."""
    fin = np.isfinite(vals)
    cnt = fin.sum(0)
    v = np.where(cnt > 0, np.where(fin, vals, 0.0).sum(0) / np.maximum(cnt, 1), np.nan)
    pos = v[lab & (ons >= MIN_ONSET)]
    neg = v[~lab]
    neg = neg[np.isfinite(neg)]
    assert np.isfinite(pos).all()
    rng = np.random.default_rng(SEED)
    ip = rng.integers(0, pos.size, (N_BOOT, pos.size))
    ing = rng.integers(0, neg.size, (N_BOOT, neg.size))
    bp = pos[ip].mean(1)
    bn = neg[ing].mean(1)
    return dict(n_pos=int(pos.size), n_neg=int(neg.size),
                oauc_pos=float(pos.mean()), oauc_pos_ci=ci(bp),
                oauc_neg=float(neg.mean()), oauc_neg_ci=ci(bn),
                delta=float(pos.mean() - neg.mean()), delta_ci=ci(bp - bn))


def ci(x):
    x = np.asarray(x, float)
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


# ------------------------------------------------------------------ M2 time-matched AUC
def build_bins(times, scores, lab, ons, nb):
    """Pair counts per 1-s bin. C[b, i, j] = sum over positive frames of video i and negative frames of
    video j in bin b of [s_p > s_q] + 0.5 [s_p = s_q]; npos[b, i], nneg[b, j] frame counts."""
    pos_ids = np.flatnonzero(lab)
    neg_ids = np.flatnonzero(~lab)
    Vp, Vn = pos_ids.size, neg_ids.size
    pa, pb, ps, na, nb_, ns = [], [], [], [], [], []
    for a, j in enumerate(pos_ids):
        t = times[j]
        m = t >= ons[j]
        pa.append(np.full(m.sum(), a)); pb.append(np.floor(nominal(t[m]) + 1e-9).astype(int)); ps.append(scores[j][m])
    for a, j in enumerate(neg_ids):
        t = times[j]
        na.append(np.full(t.size, a)); nb_.append(np.floor(nominal(t) + 1e-9).astype(int)); ns.append(scores[j])
    pa, pb, ps = np.concatenate(pa), np.concatenate(pb), np.concatenate(ps).astype(float)
    na, nb_, ns = np.concatenate(na), np.concatenate(nb_), np.concatenate(ns).astype(float)
    C = np.zeros((nb, Vp, Vn))
    npos = np.zeros((nb, Vp))
    nneg = np.zeros((nb, Vn))
    for b in range(nb):
        mp = pb == b
        mn = nb_ == b
        np.add.at(npos[b], pa[mp], 1.0)
        np.add.at(nneg[b], na[mn], 1.0)
        if mp.any() and mn.any():
            M = (ps[mp][:, None] > ns[mn][None, :]).astype(float) + 0.5 * (ps[mp][:, None] == ns[mn][None, :])
            A = np.zeros((mp.sum(), Vp)); A[np.arange(mp.sum()), pa[mp]] = 1.0
            Bm = np.zeros((mn.sum(), Vn)); Bm[np.arange(mn.sum()), na[mn]] = 1.0
            C[b] = A.T @ M @ Bm
    return C, npos, nneg, pos_ids, neg_ids


def m2_eval(Cs, nposs, nnegs, pos_ids, neg_ids, W):
    """Draw-averaged M2 for each weight row of W (R, V): video multiplicities."""
    Wp = W[:, pos_ids]
    Wn = W[:, neg_ids]
    R = W.shape[0]
    outs = []
    for d in range(Cs.shape[0]):
        C = Cs[d]
        B, Vp, Vn = C.shape
        Cp = C.transpose(1, 0, 2).reshape(Vp, B * Vn)
        X = (Wp @ Cp).reshape(R, B, Vn)
        num = np.einsum("rbj,rj->rb", X, Wn)
        dp = Wp @ nposs[d].T
        dn = Wn @ nnegs[d].T
        valid = (dp > 0) & (dn > 0)
        den = np.where(valid, dp * dn, 1.0)
        auc = np.where(valid, num / den, 0.0)
        w = np.where(valid, dp, 0.0)
        outs.append((w * auc).sum(1) / np.maximum(w.sum(1), 1e-300))
    return np.mean(outs, axis=0)


def boot_weights(idx, V):
    R = idx.shape[0]
    W = np.zeros((R, V))
    np.add.at(W, (np.arange(R)[:, None], idx), 1.0)
    return W


def m2_summary(Cs, nposs, nnegs, pos_ids, neg_ids, V, idx):
    point = float(m2_eval(Cs, nposs, nnegs, pos_ids, neg_ids, np.ones((1, V)))[0])
    boot = m2_eval(Cs, nposs, nnegs, pos_ids, neg_ids, boot_weights(idx, V))
    return dict(auc=point, ci=ci(boot))


# ------------------------------------------------------------------ M3 paired timed-F1 differences
def f1_resampled(alarm, lab, ons, idx):
    A = alarm[:, idx]                       # (D, R, V)
    return f1_stats(A, lab[idx], ons[idx])["f1"].mean(0)   # (R,)


def m3_summary(alarm, ref, lab, ons, idx):
    fa = float(f1_stats(alarm, lab, ons)["f1"].mean())
    fr = float(f1_stats(ref, lab, ons)["f1"].mean())
    d = f1_resampled(alarm, lab, ons, idx) - f1_resampled(ref, lab, ons, idx)
    return dict(f1=fa, f1_ref=fr, diff=fa - fr, diff_ci=ci(d))


# ------------------------------------------------------------------ arm evaluation
def verdict(ci_, null, higher_is_better=True):
    lo, hi = ci_
    if lo > null:
        return "above null (CI excludes %g)" % null
    if hi < null:
        return "below null (CI excludes %g)" % null
    return "not separated from %g" % null


def evaluate_arm(name, group, alarm, scores, ctx):
    """alarm: (D, V) test alarm times (NaN = none); scores: list over draws of per-video frame-score
    arrays, or None for rules without a per-frame score. ctx holds labels, onsets, times, pseudo-onsets,
    bin count, bootstrap indices and the fixed-time reference alarm."""
    lab, ons, idx, V = ctx["lab"], ctx["ons"], ctx["idx"], ctx["V"]
    st = f1_stats(alarm, lab, ons)
    row = dict(name=name, group=group, n_draws=int(alarm.shape[0]),
               timed=dict(f1=float(st["f1"].mean()), precision=float(st["precision"].mean()),
                          recall=float(st["recall"].mean()), contest_f1=float(st["contest_f1"].mean())),
               f1_per_draw=[float(x) for x in st["f1"]])
    if scores is not None:
        vals = np.array([m1_vals(ctx["times"], scores[d], lab, ons, ctx["pseudo"])
                         for d in range(len(scores))])
        row["M1"] = m1_summary(vals, lab, ons)
        bins = [build_bins(ctx["times"], scores[d], lab, ons, ctx["nb"]) for d in range(len(scores))]
        Cs = np.array([b[0] for b in bins]); npo = np.array([b[1] for b in bins])
        nne = np.array([b[2] for b in bins])
        row["M2"] = m2_summary(Cs, npo, nne, bins[0][3], bins[0][4], V, idx)
        row["M1"]["vs_null"] = verdict(row["M1"]["delta_ci"], 0.0)
        row["M2"]["vs_null"] = verdict(row["M2"]["ci"], 0.5)
    else:
        row["M1"] = None
        row["M2"] = None
    row["M3_vs_fixed"] = m3_summary(alarm, ctx["alarm_fixed"], lab, ons, idx)
    row["M3_vs_fixed"]["vs_null"] = verdict(row["M3_vs_fixed"]["diff_ci"], 0.0)
    return row


def make_ctx(times, lab, ons, dur, pool_train_onsets):
    V = len(times)
    nb = int(max(np.floor(nominal(t[-1]) + 1e-9) for t in times)) + 1
    pseudo = pseudo_onsets(pool_train_onsets, dur, lab)
    idx = np.random.default_rng(SEED).integers(0, V, (N_BOOT, V))
    return dict(times=times, lab=np.asarray(lab, bool), ons=np.where(lab, ons, 0.0), V=V, nb=nb,
                pseudo=pseudo, idx=idx, alarm_fixed=None)



def alarm_profile(alarm, period):
    """Descriptive: share of test alarms in [period, period + 0.25] s, share without alarm, median alarm time."""
    a = np.asarray(alarm, float)
    fin = np.isfinite(a)
    near = fin & (a >= period - 1e-9) & (a <= period + 0.25 + 1e-9)
    return dict(share_alarm_at_period=float(near.sum() / a.size), share_no_alarm=float((~fin).sum() / a.size),
                median_alarm_s=float(np.median(a[fin])) if fin.any() else None)


def add_ramp_verdicts(rows):
    """M2 is compared with its chance level 0.5 (vs_null) and, separately, with the ramp row's own M2 point."""
    ramp = [r for r in rows if r["name"].startswith("Time ramp")][0]
    rv = ramp["M2"]["auc"]
    for r in rows:
        if r["M2"] is None:
            continue
        lo, hi = r["M2"]["ci"]
        r["M2"]["vs_ramp_point"] = rv
        r["M2"]["vs_ramp"] = ("above ramp (CI lower bound > ramp point %.3f)" % rv if lo > rv else
                              "below ramp (CI upper bound < ramp point %.3f)" % rv if hi < rv else
                              "not separated from ramp point %.3f" % rv)

def write_section(path, section):
    txt = open(path, encoding="utf-8").read()
    if MARK_START in txt and MARK_END in txt:
        pre = txt.split(MARK_START)[0]
        post = txt.split(MARK_END)[1]
        txt = pre + section + post
    else:
        txt = txt.rstrip() + "\n\n" + section + "\n"
    open(path, "w", encoding="utf-8").write(txt)


def to_json(o):
    if isinstance(o, dict):
        return {str(k): to_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_json(v) for v in o]
    if isinstance(o, np.ndarray):
        return to_json(o.tolist())
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:.{nd}f}"


def fci(c, nd=3):
    if c is None:
        return "n/a"
    return f"{fmt(c[0], nd)}, {fmt(c[1], nd)}"



def paperA_markdown(out):
    rows = out["rows"]
    L_ = []
    L_.append(MARK_START)
    L_.append("")
    L_.append("## Trend-robust controls")
    L_.append("")
    L_.append("Generated by `code/null_controls.py` (JSON: `null_controls.json`). Test split only (100 videos: 50 pos, 50 neg). "
              "Score series are the per-frame series of each arm at 2 fps (persistent area, or persistent novelty for CLS), "
              "with the frozen configs of `chosen_config.json`. Null rules are chosen on the 400 training videos only: "
              "fixed-time t0 on a 0.5 s grid (alarm = first sampled frame whose nominal time >= t0; the reported alarm time is that sample's timestamp), random-score theta on a 0.01 grid, both by timed F1 (first maximiser). "
              "M1 = contrastive onset AUC with pseudo-onsets for negatives (20 per negative, seed 0, drawn from train onsets "
              ">= 4 s and <= duration - 1 s); M2 = time-matched AUC over 1-s elapsed-time bins, weighted by positive frames; "
              "M3 = paired bootstrap difference of timed F1 (2000 video resamples). Delta OAUC and M3 CIs are 95% percentile "
              "intervals from 2000 resamples (M1: positives and negatives resampled independently). A null is beaten when its "
              "CI excludes the null value: Delta OAUC = 0 (ramp, random), M2 = 0.5 (chance; the ramp row also gives its own M2 value, "
              "and 'vs ramp value' compares a CI with that point), dF1 = 0 (fixed-time alarm).")
    L_.append("")
    L_.append("Pseudo-onset pool: %d train positives with onset >= 4 s. Negatives with no admissible pseudo-onset: %d. "
              "Eligible test positives (onset >= 4 s): %d." % (out["protocol"]["pseudo_pool_train_pos_onset_ge4"],
              out["protocol"]["negatives_without_admissible_pseudo_onset"], out["protocol"]["n_onset_eligible"]))
    L_.append("")
    L_.append("### Table A1. Onset AUC (M1) and time-matched AUC (M2)")
    L_.append("")
    L_.append("| Row | OAUC_pos [95% CI] | OAUC_neg [95% CI] | Delta OAUC [95% CI] | M2 AUC [95% CI] |")
    L_.append("|---|---|---|---|---|")
    for r in rows:
        if r["M1"] is None:
            L_.append(f"| {r['name']} | n/a | n/a | n/a | n/a |")
            continue
        m1, m2 = r["M1"], r["M2"]
        L_.append(f"| {r['name']} | {fmt(m1['oauc_pos'])} [{fci(m1['oauc_pos_ci'], 2)}] | "
                  f"{fmt(m1['oauc_neg'])} [{fci(m1['oauc_neg_ci'], 2)}] | "
                  f"{fmt(m1['delta'])} [{fci(m1['delta_ci'], 2)}] | "
                  f"{fmt(m2['auc'])} [{fci(m2['ci'], 2)}] |")
    L_.append("")
    L_.append("### Table A2. Timed and contest-window F1 with the paired difference to the fixed-time alarm (M3)")
    L_.append("")
    L_.append("| Row | Timed F1 | Timed P | Timed R | Contest F1 | dF1 vs fixed-time [95% CI] |")
    L_.append("|---|---|---|---|---|---|")
    for r in rows:
        t_, m3 = r["timed"], r["M3_vs_fixed"]
        L_.append(f"| {r['name']} | {fmt(t_['f1'])} | {fmt(t_['precision'])} | {fmt(t_['recall'])} | "
                  f"{fmt(t_['contest_f1'])} | {fmt(m3['diff'])} [{fci(m3['diff_ci'], 2)}] |")
    L_.append("")
    L_.append("Fixed-time alarm: t0 = %.1f s (train timed F1 %.3f). Ramp rows coincide with the fixed-time rule by construction "
              "(same train-selected t0). Random score: theta = %.2f (train timed F1 %.3f)." % (
                  rows[0]["theta"], rows[0]["train_f1"], rows[2]["theta"], rows[2]["train_f1"]))
    L_.append("")
    L_.append("### Table A2b. Where the alarms fall (descriptive, test)")
    L_.append("")
    L_.append("| Row | Share of alarms in [P, P+0.25] s | Share with no alarm | Median alarm time (s) |")
    L_.append("|---|---|---|---|")
    for r in rows:
        if r.get("alarm_profile"):
            ap = r["alarm_profile"]
            L_.append(f"| {r['name']} | {fmt(ap['share_alarm_at_period'], 2)} | {fmt(ap['share_no_alarm'], 2)} | "
                      f"{fmt(ap['median_alarm_s'], 2)} |")
    L_.append("")
    L_.append("Persistence rows with P = 6 s: the first persistent area of 2 or more cells (DINOv2) appears at P for most "
              "videos, because novelty is measured against the first frame and the run-length rule fires after L samples "
              "from the start of the video. The alarm is then effectively a fixed-time alarm at P.")
    L_.append("")
    L_.append("### Table A3. Persistence minus no-persistence (M3, paired bootstrap)")
    L_.append("")
    L_.append("| Representation | Persistence row | No-persistence row | dF1 [95% CI] |")
    L_.append("|---|---|---|---|")
    for p in out["persistence_vs_no_persistence_M3"]:
        L_.append(f"| {p['rep']} | {p['persist']} | {p['no_persist']} | {fmt(p['diff'])} [{fci(p['diff_ci'], 2)}] |")
    L_.append("")
    L_.append("### Table A4. Hyper-parameters that differ between each persistence row and its no-persistence row")
    L_.append("")
    L_.append("| Representation | Differing hyper-parameters (persistence / no persistence) | Identical |")
    L_.append("|---|---|---|")
    for rep, h in out["hyperparameter_differences"].items():
        d = "; ".join(f"{k}: {v['persist']} / {v['no_persist']}" for k, v in h["differs"].items())
        L_.append(f"| {rep} | {d} | {', '.join(h['same'])} |")
    L_.append("")
    L_.append("### Which methods beat the nulls (CI excludes the null value)")
    L_.append("")
    for r in rows:
        if r["group"] == "null" and r["name"].startswith("Fixed"):
            continue
        bits = []
        if r["M1"] is not None:
            bits.append("M1 vs ramp: " + r["M1"]["vs_null"])
            bits.append("M2 vs chance 0.5: " + r["M2"]["vs_null"])
            bits.append("M2 vs ramp value: " + r["M2"]["vs_ramp"])
        bits.append("M3 vs fixed-time: " + r["M3_vs_fixed"]["vs_null"])
        L_.append(f"- {r['name']}: " + "; ".join(bits) + ".")
    L_.append("")
    L_.append(MARK_END)
    return "\n".join(L_)

# ------------------------------------------------------------------ Paper A driver
def main():
    import evaluate as E
    import event_eval as EV

    meta = E.load_meta()
    raw = json.load(open(META))["videos"]
    tr = np.where(meta["split"] == "train")[0]
    te = np.where(meta["split"] == "test")[0]
    lab_all = meta["label"]
    ons_all = np.where(lab_all, np.nan_to_num(meta["onset"]), 0.0)

    def t_of(sp, v):
        return np.load(os.path.join(E.SER, "dino", sp, v + ".npz"))["t"].astype(float)

    times_tr = [t_of(meta["split"][i], meta["video"][i]) for i in tr]
    times_te = [t_of(meta["split"][i], meta["video"][i]) for i in te]
    lab_tr, ons_tr = lab_all[tr], ons_all[tr]
    lab_te, ons_te = lab_all[te], ons_all[te]
    dur_te = np.array([float(raw[i]["label_duration_s"]) for i in te])
    pool = list(ons_all[tr][lab_tr])
    elig = lab_te & (ons_te >= MIN_ONSET)
    assert elig.sum() == 38, int(elig.sum())

    ctx = make_ctx(times_te, lab_te, ons_te, dur_te, pool)
    nulls = null_arms(times_tr, lab_tr, ons_tr, times_te)
    ctx["alarm_fixed"] = nulls["fixed"]["alarm"][None]

    rows = []
    # reference rows
    fixed = nulls["fixed"]
    fixed_row = dict(name="Fixed-time alarm (N0 i)", group="null", n_draws=1,
                     timed=dict(f1=float(f1_stats(fixed["alarm"][None], lab_te, ons_te)["f1"][0]),
                                precision=float(f1_stats(fixed["alarm"][None], lab_te, ons_te)["precision"][0]),
                                recall=float(f1_stats(fixed["alarm"][None], lab_te, ons_te)["recall"][0]),
                                contest_f1=float(f1_stats(fixed["alarm"][None], lab_te, ons_te)["contest_f1"][0])),
                     theta=fixed["theta"], train_f1=fixed["train_f1"], M1=None, M2=None)
    fixed_row["M3_vs_fixed"] = dict(f1=fixed_row["timed"]["f1"], f1_ref=fixed_row["timed"]["f1"],
                                    diff=0.0, diff_ci=[0.0, 0.0], vs_null="reference")
    rows.append(fixed_row)
    for key, label in [("ramp", "Time ramp s(t)=t (N0 ii)"), ("random", "Random score U(0,1) (N0 iii)")]:
        nd = nulls[key]
        r = evaluate_arm(label, "null", nd["alarm"][None], [nd["scores"]], ctx)
        r["theta"] = nd["theta"]; r["train_f1"] = nd["train_f1"]
        rows.append(r)

    # persistence and no-persistence arms with the frozen configs
    frozen = json.load(open(os.path.join(PA_RES, "chosen_config.json")))["frozen_configs"]
    ev_ref = json.load(open(os.path.join(PA_RES, "event_metrics.json")))["persistence_and_ablations"]
    arm_alarm = {}
    for key, label, grp in [("dino_persist", "DINOv2 patch persistence", "persist"),
                            ("pixel_persist", "Pixel MOG2 persistence", "persist"),
                            ("cls_persist", "CLS persistence", "persist"),
                            ("dino_no_persistence", "DINOv2, no persistence", "nopersist"),
                            ("pixel_no_persistence", "Pixel, no persistence", "nopersist"),
                            ("cls_no_persistence", "CLS, no persistence", "nopersist")]:
        fz = frozen[key]
        rep, c, a = fz["rep"], fz["cfg_index"], fz["a"]
        times, area, score = EV.load_test_series(rep, c, meta, te)
        alarm = alarms_for(times, area, a)[None]
        r = evaluate_arm(label, grp, alarm, [score], ctx)
        r.update(key=key, rep=rep, config=fz["cfg"], a=a)
        # reproduce the frozen F1 from event_eval (consistency check)
        assert abs(r["timed"]["f1"] - ev_ref[key]["timed_f1"]) < 1e-9, (key, r["timed"]["f1"], ev_ref[key]["timed_f1"])
        assert abs(r["M1"]["oauc_pos"] - ev_ref[key]["onset_auc_mean"]) < 1e-9, key
        rows.append(r)
        arm_alarm[key] = alarm

    add_ramp_verdicts(rows)
    for r in rows:
        if r.get("key"):
            r["alarm_profile"] = alarm_profile(arm_alarm[r["key"]][0], frozen[r["key"]]["cfg"]["P"])

    persist_pairs = []
    for rep, pk, nk in [("DINOv2", "dino_persist", "dino_no_persistence"),
                        ("Pixel", "pixel_persist", "pixel_no_persistence"),
                        ("CLS", "cls_persist", "cls_no_persistence")]:
        d = m3_summary(arm_alarm[pk], arm_alarm[nk], lab_te, ons_te, ctx["idx"])
        d["vs_null"] = verdict(d["diff_ci"], 0.0)
        persist_pairs.append(dict(rep=rep, persist=pk, no_persist=nk, **d))

    hyper_diff = {}
    for rep, pk, nk in [("dino", "dino_persist", "dino_no_persistence"),
                        ("pix", "pixel_persist", "pixel_no_persistence"),
                        ("cls", "cls_persist", "cls_no_persistence")]:
        a_, b_ = frozen[pk], frozen[nk]
        diffs = {}
        for k in sorted(set(a_["cfg"]) | set(b_["cfg"])):
            if a_["cfg"].get(k) != b_["cfg"].get(k):
                diffs[k] = dict(persist=a_["cfg"].get(k), no_persist=b_["cfg"].get(k))
        if a_["a"] != b_["a"]:
            diffs["a (alarm threshold)"] = dict(persist=a_["a"], no_persist=b_["a"])
        hyper_diff[rep] = dict(persist_cfg_index=a_["cfg_index"], no_persist_cfg_index=b_["cfg_index"],
                               differs=diffs,
                               same=[k for k in a_["cfg"] if a_["cfg"][k] == b_["cfg"].get(k)])

    out = dict(
        protocol=dict(tolerance_s=TOL, min_onset_s=MIN_ONSET, n_boot=N_BOOT, seed=SEED,
                      n_test=int(te.size), n_test_pos=int(lab_te.sum()), n_test_neg=int((~lab_te).sum()),
                      n_onset_eligible=int(elig.sum()), n_pseudo=N_PSEUDO,
                      pseudo_pool_train_pos_onset_ge4=int(sum(1 for o in pool if o >= MIN_ONSET)),
                      fixed_grid_step_s=FIXED_STEP, random_grid=[0.0, 1.0, 0.01],
                      source="frozen configs (chosen_config.json); thresholds and t0 chosen on the 400 training videos"),
        rows=rows,
        persistence_vs_no_persistence_M3=persist_pairs,
        hyperparameter_differences=hyper_diff,
    )
    neg_pseudo_empty = int(sum(1 for j, v in ctx["pseudo"].items() if v.size == 0))  # noqa
    out["protocol"]["negatives_without_admissible_pseudo_onset"] = neg_pseudo_empty
    with open(os.path.join(PA_RES, "null_controls.json"), "w", encoding="utf-8") as f:
        json.dump(to_json(out), f, indent=1)
    write_section(os.path.join(PA_RES, "RESULTS.md"), paperA_markdown(out))
    print("wrote null_controls.json and RESULTS.md section", flush=True)
    for r in rows:
        m1 = r["M1"]; m2 = r["M2"]; m3 = r["M3_vs_fixed"]
        print(f"{r['name'][:30]:30s} F1 {r['timed']['f1']:.3f} "
              f"dOAUC {m1['delta'] if m1 else float('nan'):+.3f} {fci(m1['delta_ci']) if m1 else ''} "
              f"M2 {m2['auc'] if m2 else float('nan'):.3f} dF1 {m3['diff']:+.3f} {fci(m3['diff_ci'])}", flush=True)
    for p in persist_pairs:
        print(p["rep"], "persist-nopersist dF1", round(p["diff"], 3), fci(p["diff_ci"]), flush=True)


if __name__ == "__main__":
    main()
