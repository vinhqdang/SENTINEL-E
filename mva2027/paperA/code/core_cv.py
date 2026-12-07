#!/usr/bin/env python3
"""CORE: 5-fold stratified CV on the 400 training videos (grouped by video), config selection, and GATE.

Run: python3 -I /home/user/SENTINEL-E/mva2027/paperA/code/core_cv.py
Resumable: each completed fold is saved atomically to /home/user/mva_cache/paperA/core/cv_fold{i}.pkl;
a restart reruns only the folds without a file. Test videos are NOT scored here.
Outputs (results/core/): cv_log.json, cv_selected.json, gate.json, cv_run.log.
Selection objective: mean over the 5 held-out folds of timed F1 (first maximiser in grid order).
"""
import os
import sys
import json
import time
import pickle
from collections import OrderedDict

sys.path.insert(0, "/home/user/SENTINEL-E/mva2027/paperA/code")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
import core_lib as C  # noqa: E402
import null_controls as NC  # noqa: E402

torch.set_num_threads(2)
SEED_CV = 0
T0 = time.time()
CACHE = "/home/user/mva_cache/paperA/core"
LOG = open(os.path.join(C.RES, "cv_run.log"), "a", encoding="utf-8")


def log(msg):
    line = f"[{time.time() - T0:7.1f} s] {msg}"
    print(line, flush=True)
    LOG.write(line + "\n")
    LOG.flush()


def spec_table():
    """Fit specs -> list of (arm, n, L). A fit spec is shared by every arm that uses it."""
    specs = OrderedDict()
    for arm, a in C.ARMS.items():
        for kind in C.SCORERS:
            for lam in C.LAMS:
                for tref in (C.TREFS if a["tref"] else [None]):
                    for m in (C.MS if a["m"] else [None]):
                        key = (a["mode"], a["within"], kind, lam, tref, m)
                        specs.setdefault(key, [])
                        for (n, L) in a["post"]:
                            specs[key].append((arm, n, L))
    return specs


def cfg_dict(spec, arm, n, L):
    mode, within, kind, lam, tref, m = spec
    return dict(arm=arm, mode=mode, within_negatives=within, scorer=kind, L2=lam,
                T_ref_s=tref, m=m, pool_n=n, persist_L=L)


def run_fold(D, specs, fi, tr_p, ho_p, trI, lab, ons, times):
    """Fit and evaluate every arm-config on one fold. Returns a picklable dict."""
    t_f = time.time()
    tr_g = trI[tr_p]
    lab_tr, ons_tr, times_tr = lab[tr_p], ons[tr_p], [times[p] for p in tr_p]
    lab_ho, ons_ho, times_ho = lab[ho_p], ons[ho_p], [times[p] for p in ho_p]
    nulls = NC.null_arms(times_tr, lab_tr, ons_tr, times_ho)
    out = dict(fixed_alarm=nulls["fixed"]["alarm"], fixed_t0=nulls["fixed"]["theta"],
               fixed_train_f1=nulls["fixed"]["train_f1"],
               fixed_ho_f1=float(NC.f1_stats(nulls["fixed"]["alarm"], lab_ho, ons_ho)["f1"]), cfg={})
    log(f"fold {fi}: fixed-time t0={nulls['fixed']['theta']} train F1={nulls['fixed']['train_f1']:.3f}")
    preps = {}
    for spec, uses in specs.items():
        mode, within, kind, lam, tref, m = spec
        pkey = (mode, tref if tref is not None else 1.0)
        if pkey not in preps:
            preps[pkey] = C.prepare(D, tr_g, pkey[1], mode, seed=SEED_CV)
        net, s = C.fit(D, preps[pkey], kind, within, lam, m, seed=SEED_CV)
        _, FL = C.frame_logits_all(D, net, s, pkey[1], mode, m, vids=D["trI"])
        for (arm, n, L) in uses:
            S_all, A_all, vs_all = C.split_series(FL, D, D["trI"], n, L)
            A_tr = [A_all[p] for p in tr_p]
            th, f_tr = C.choose_theta(times_tr, A_tr, lab_tr, ons_tr)
            al_ho = C.alarms(times_ho, [A_all[p] for p in ho_p], th)
            out["cfg"][(arm, spec, n, L)] = dict(
                alarm_ho=al_ho, S_ho=[S_all[p] for p in ho_p], vs_ho=vs_all[ho_p],
                thr=float(th), train_f1=float(f_tr),
                ho_f1=float(NC.f1_stats(al_ho, lab_ho, ons_ho)["f1"]))
    log(f"fold {fi}: done in {time.time() - t_f:.0f} s")
    return out


def main():
    D = C.load_all()
    trI = C.tr_idx(D)
    D["trI"] = trI
    lab = D["lab"][trI]
    ons = D["ons"][trI]
    dur = D["dur"][trI]
    times = [D["times"][v] for v in trI]
    N = len(trI)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED_CV)
    folds = [(np.array(a), np.array(b)) for a, b in skf.split(np.zeros(N), lab.astype(int))]
    specs = spec_table()
    n_cfg = sum(len(v) for v in specs.values())
    log(f"loaded {len(D['names'])} videos; train {N}; folds {[len(b) for _, b in folds]}; "
        f"fit specs {len(specs)}; config evaluations {n_cfg}")

    fold_out = []
    for fi, (tr_p, ho_p) in enumerate(folds):
        pth = os.path.join(CACHE, f"cv_fold{fi}.pkl")
        if os.path.exists(pth):
            with open(pth, "rb") as fh:
                fold_out.append(pickle.load(fh))
            log(f"fold {fi}: loaded from {pth}")
            continue
        res = run_fold(D, specs, fi, tr_p, ho_p, trI, lab, ons, times)
        tmp = pth + ".tmp"
        with open(tmp, "wb") as fh:
            pickle.dump(res, fh)
        os.replace(tmp, pth)
        fold_out.append(res)

    # ---- merge fold results into per-config accumulators
    acc = OrderedDict()
    for spec, uses in specs.items():
        for (arm, n, L) in uses:
            acc[(arm, spec, n, L)] = dict(cfg=cfg_dict(spec, arm, n, L), alarm=np.full(N, np.nan),
                                          S=[None] * N, vs=np.full(N, np.nan), thr=[], train_f1=[], ho_f1=[])
    fixed_alarm = np.full(N, np.nan)
    fixed_info, fixed_ho_f1 = [], []
    for fi, ((tr_p, ho_p), fo) in enumerate(zip(folds, fold_out)):
        fixed_alarm[ho_p] = fo["fixed_alarm"]
        fixed_info.append(dict(fold=fi, t0=fo["fixed_t0"], train_f1=fo["fixed_train_f1"]))
        fixed_ho_f1.append(fo["fixed_ho_f1"])
        for key, r in fo["cfg"].items():
            A_ = acc[key]
            A_["alarm"][ho_p] = r["alarm_ho"]
            for k, p in enumerate(ho_p):
                A_["S"][p] = r["S_ho"][k]
            A_["vs"][ho_p] = r["vs_ho"]
            A_["thr"].append(r["thr"])
            A_["train_f1"].append(r["train_f1"])
            A_["ho_f1"].append(r["ho_f1"])
    log(f"merged {len(fold_out)} folds")

    ctx = NC.make_ctx(times, lab, ons, dur, list(ons[lab]))
    pseudo = {}
    for fi, (tr_p, ho_p) in enumerate(folds):
        ps = NC.pseudo_onsets(list(ons[tr_p][lab[tr_p]]), dur[ho_p], lab[ho_p])
        for k, p in enumerate(ho_p):
            pseudo[int(p)] = ps.get(k, np.array([], float))
    for p in range(N):
        pseudo.setdefault(p, np.array([], float))
    ctx["pseudo"] = pseudo
    ctx["alarm_fixed"] = fixed_alarm[None]
    fixed_f1 = float(np.mean(fixed_ho_f1))
    fixed_pooled = float(NC.f1_stats(fixed_alarm, lab, ons)["f1"])
    log(f"fixed-time OOF: pooled timed F1 {fixed_pooled:.3f}; fold mean {fixed_f1:.3f}")

    # M1 is undefined for positives with no frame at or after onset (onset beyond the last sample).
    # Such positives are excluded from M1 only (onset set to 0 for M1 calls); they stay in timed F1 and M2.
    bad = np.array([bool(lab[i] and ons[i] >= NC.MIN_ONSET and not (times[i] >= ons[i]).any()) for i in range(N)])
    ons_m1 = np.where(bad, 0.0, ons)
    m1_excluded = [D["names"][trI[i]] for i in np.flatnonzero(bad)]
    log(f"M1 excludes {len(m1_excluded)} positives with no post-onset frame: {m1_excluded}")

    keys = list(acc.keys())
    log_rows = []
    for key in keys:
        A_ = acc[key]
        st = NC.f1_stats(A_["alarm"][None], lab, ons)
        m1 = NC.m1_summary(np.array([NC.m1_vals(times, A_["S"], lab, ons_m1, pseudo)]), lab, ons_m1)
        log_rows.append(dict(A_["cfg"], selection_mean_ho_f1=float(np.mean(A_["ho_f1"])),
                             fold_ho_f1=A_["ho_f1"], fold_train_f1=A_["train_f1"], fold_thresholds=A_["thr"],
                             oof_timed_f1=float(st["f1"][0]), oof_precision=float(st["precision"][0]),
                             oof_recall=float(st["recall"][0]), oof_contest_f1=float(st["contest_f1"][0]),
                             oof_video_auc=float(NC.L.auc(A_["vs"], lab)),
                             M1_delta=m1["delta"], M1_delta_ci=m1["delta_ci"],
                             M1_oauc_pos=m1["oauc_pos"], M1_oauc_neg=m1["oauc_neg"]))
    best = OrderedDict()
    for arm in C.ARMS:
        idx_arm = [i for i, r in enumerate(log_rows) if r["arm"] == arm]
        bi = max(idx_arm, key=lambda i: (log_rows[i]["selection_mean_ho_f1"], -i))
        best[arm] = bi
        br = log_rows[bi]
        log(f"arm {arm}: selected scorer={br['scorer']} L2={br['L2']} T_ref={br['T_ref_s']} m={br['m']} "
            f"n={br['pool_n']} L={br['persist_L']}; sel F1 {br['selection_mean_ho_f1']:.3f}; "
            f"M1 {br['M1_delta']:.3f} {br['M1_delta_ci']}")

    json.dump(dict(protocol=dict(folds=5, stratified=True, shuffle=True, random_state=SEED_CV,
                                 selection="max mean over 5 held-out folds of timed F1 (first maximiser)",
                                 n_configs_total=len(log_rows)),
                   fixed_time=dict(per_fold=fixed_info, fold_mean_ho_f1=fixed_f1, pooled_oof_f1=fixed_pooled),
                   configs=log_rows),
              open(os.path.join(C.RES, "cv_log.json"), "w", encoding="utf-8"), indent=1, default=float)

    sel_rows = OrderedDict()
    for arm, bi in best.items():
        A_ = acc[keys[bi]]
        ev = NC.evaluate_arm(arm, "CV-OOF", A_["alarm"][None], None, ctx)   # timed F1 and M3 only
        m1 = NC.m1_summary(np.array([NC.m1_vals(times, A_["S"], lab, ons_m1, pseudo)]), lab, ons_m1)
        m1["vs_null"] = NC.verdict(m1["delta_ci"], 0.0)
        m1["excluded_positives_no_post_onset_frame"] = m1_excluded
        ev["M1"] = m1
        Cb, npo_, nne_, pid, nid = NC.build_bins(times, A_["S"], lab, ons, ctx["nb"])
        m2 = NC.m2_summary(np.array([Cb]), np.array([npo_]), np.array([nne_]), pid, nid, N, ctx["idx"])
        m2["vs_null"] = NC.verdict(m2["ci"], 0.5)
        ev["M2"] = m2
        ev["cfg"] = A_["cfg"]
        sel_rows[arm] = ev
        log(f"OOF eval {arm}: timed F1 {ev['timed']['f1']:.3f}, M1 delta {ev['M1']['delta']:.3f} "
            f"{ev['M1']['delta_ci']}, M3 vs fixed {ev['M3_vs_fixed']['diff']:.3f} {ev['M3_vs_fixed']['diff_ci']}")
    json.dump(dict(selected={a: log_rows[i] for a, i in best.items()}, rows=sel_rows,
                   fixed_oof=dict(timed_f1=fixed_pooled, per_fold=fixed_info)),
              open(os.path.join(C.RES, "cv_selected.json"), "w", encoding="utf-8"), indent=1, default=float)

    core = sel_rows["core"]
    m1_lo = core["M1"]["delta_ci"][0]
    m3 = core["M3_vs_fixed"]
    gate_m1 = bool(m1_lo > 0)
    gate_f1 = bool(m3["diff"] > 0)
    passed = gate_m1 and gate_f1
    gate = dict(passed=passed,
                criteria=dict(M1_delta_ci_lower_gt_0=gate_m1, timed_F1_mean_diff_vs_fixed_gt_0=gate_f1),
                M1_delta=core["M1"]["delta"], M1_delta_ci=core["M1"]["delta_ci"],
                timed_F1_core=m3["f1"], timed_F1_fixed=m3["f1_ref"],
                timed_F1_diff=m3["diff"], timed_F1_diff_ci=m3["diff_ci"],
                selected_config=log_rows[best["core"]] and {k: log_rows[best["core"]][k] for k in
                    ["arm", "mode", "within_negatives", "scorer", "L2", "T_ref_s", "m", "pool_n", "persist_L"]},
                note="Gate on out-of-fold predictions of the 400 training videos. Test not scored in this step.")
    json.dump(gate, open(os.path.join(C.RES, "gate.json"), "w", encoding="utf-8"), indent=1, default=float)
    log(f"GATE: {'PASS' if passed else 'FAIL'} | M1 delta CI low {m1_lo:.3f} (need > 0) | "
        f"timed F1 diff {m3['diff']:.3f} {m3['diff_ci']} (need > 0)")


if __name__ == "__main__":
    main()
