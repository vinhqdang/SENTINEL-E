#!/usr/bin/env python3
"""CORE: 5-fold stratified CV on the 400 training videos (grouped by video), config selection, and GATE.

Run: python3 -I /home/user/SENTINEL-E/mva2027/paperA/code/core_cv.py
Test videos are NOT loaded for scoring here. Outputs (results/core/):
  cv_log.json       every config of every arm: fold-level held-out / training timed F1, thresholds, OOF
                    timed F1, OOF M1 (delta, CI), OOF video AUC
  cv_selected.json  selected (frozen) config per arm and the OOF evaluation rows (M1, M2, timed F1, M3 vs fixed)
  gate.json         gate decision (core_test.py reads it and scores test only if pass == true)
Selection objective: mean over the 5 held-out folds of the timed F1 (first maximiser in grid order).
Fixed-time alarm t0 and every CORE threshold are chosen on the training folds of each split.
"""
import os
import sys
import json
import time
from collections import OrderedDict

sys.path.insert(0, "/home/user/SENTINEL-E/mva2027/paperA/code")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
import core_lib as C  # noqa: E402
import null_controls as NC  # noqa: E402

torch.set_num_threads(3)
SEED_CV = 0
T0 = time.time()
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


def main():
    D = C.load_all()
    trI = C.tr_idx(D)                       # 400 training videos, ascending global index
    lab = D["lab"][trI]
    ons = D["ons"][trI]
    dur = D["dur"][trI]
    times = [D["times"][v] for v in trI]
    N = len(trI)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED_CV)
    folds = [(np.array(a), np.array(b)) for a, b in skf.split(np.zeros(N), lab.astype(int))]
    log(f"loaded {len(D['names'])} videos; train {N}; folds {[len(b) for _, b in folds]}")

    specs = spec_table()
    n_cfg = sum(len(v) for v in specs.values())
    log(f"fit specs {len(specs)}; config evaluations {n_cfg}")

    # per arm/config accumulators
    acc = OrderedDict()
    for spec, uses in specs.items():
        for (arm, n, L) in uses:
            key = (arm, spec, n, L)
            acc[key] = dict(cfg=cfg_dict(spec, arm, n, L), alarm=np.full(N, np.nan), S=[None] * N,
                            vs=np.full(N, np.nan), thr=[], train_f1=[], ho_f1=[])
    if acc is None:
        pass
    fixed_alarm = np.full(N, np.nan) if fixed_alarm is None else fixed_alarm
    fixed_info = [] if fixed_info is None else fixed_info
    fixed_ho_f1 = [] if fixed_ho_f1 is None else fixed_ho_f1

    state_path = "/home/user/mva_cache/paperA/core/cv_state.pkl"
    if "--resume-summary" in sys.argv:
        import pickle
        with open(state_path, "rb") as fh:
            acc, fixed_alarm, fixed_info, fixed_ho_f1 = pickle.load(fh)
        log("resumed fold-level state from cache")
        folds_loop = []
    else:
        acc, fixed_alarm, fixed_info, fixed_ho_f1 = None, None, None, None
        folds_loop = folds
    if acc is None:
        pass
    for fi, (tr_p, ho_p) in enumerate(folds_loop):
        t_f = time.time()
        tr_g, ho_g = trI[tr_p], trI[ho_p]
        lab_tr, ons_tr, times_tr = lab[tr_p], ons[tr_p], [times[p] for p in tr_p]
        lab_ho, ons_ho, times_ho = lab[ho_p], ons[ho_p], [times[p] for p in ho_p]
        nulls = NC.null_arms(times_tr, lab_tr, ons_tr, times_ho)
        fixed_alarm[ho_p] = nulls["fixed"]["alarm"]
        fixed_info.append(dict(fold=fi, t0=nulls["fixed"]["theta"], train_f1=nulls["fixed"]["train_f1"]))
        fixed_ho_f1.append(float(NC.f1_stats(nulls["fixed"]["alarm"], lab_ho, ons_ho)["f1"]))
        log(f"fold {fi}: fixed-time t0={nulls['fixed']['theta']} train F1={nulls['fixed']['train_f1']:.3f}")

        preps = {}
        for spec, uses in specs.items():
            mode, within, kind, lam, tref, m = spec
            pkey = (mode, tref if tref is not None else 1.0)
            if pkey not in preps:
                preps[pkey] = C.prepare(D, tr_g, pkey[1], mode, seed=SEED_CV)
            prep = preps[pkey]
            net, s = C.fit(D, prep, kind, within, lam, m, seed=SEED_CV)
            _, FL = C.frame_logits_all(D, net, s, pkey[1], mode, m, vids=trI)
            for (arm, n, L) in uses:
                ak = (arm, spec, n, L)
                A_ = acc[ak]
                S_all, A_all, vs_all = C.split_series(FL, D, trI, n, L)
                A_tr = [A_all[p] for p in tr_p]
                th, f_tr = C.choose_theta(times_tr, A_tr, lab_tr, ons_tr)
                al_ho = C.alarms(times_ho, [A_all[p] for p in ho_p], th)
                A_["alarm"][ho_p] = al_ho
                for p in ho_p:
                    A_["S"][p] = S_all[p]
                A_["vs"][ho_p] = vs_all[ho_p]
                A_["thr"].append(float(th))
                A_["train_f1"].append(float(f_tr))
                A_["ho_f1"].append(float(NC.f1_stats(al_ho, lab_ho, ons_ho)["f1"]))
        log(f"fold {fi}: done {len(acc)} arm-configs in {time.time() - t_f:.0f} s")

    if not folds_loop:
        pass
    else:
        import pickle
        with open(state_path, "wb") as fh:
            pickle.dump((acc, fixed_alarm, fixed_info, fixed_ho_f1), fh)
        log("saved fold-level state to cache")

    # ---- per-config summaries (cheap metrics for all configs)
    ctx = NC.make_ctx(times, lab, ons, dur, list(ons[lab]))
    pseudo = {}
    for fi, (tr_p, ho_p) in enumerate(folds):
        pool_f = list(ons[tr_p][lab[tr_p]])
        ps = NC.pseudo_onsets(pool_f, dur[ho_p], lab[ho_p])
        for k, p in enumerate(ho_p):
            pseudo[int(p)] = ps.get(k, np.array([], float))
    for p in range(N):
        pseudo.setdefault(p, np.array([], float))
    ctx["pseudo"] = pseudo
    ctx["alarm_fixed"] = fixed_alarm[None]
    fixed_f1 = float(np.mean(fixed_ho_f1))
    log(f"fixed-time OOF: pooled timed F1 {float(NC.f1_stats(fixed_alarm, lab, ons)['f1']):.3f}; fold mean {fixed_f1:.3f}")

    log_rows = []
    keys = list(acc.keys())
    for key in keys:
        A_ = acc[key]
        S_list = A_["S"]
        st = NC.f1_stats(A_["alarm"][None], lab, ons)
        m1 = NC.m1_summary(np.array([NC.m1_vals(times, S_list, lab, ons, pseudo)]), lab, ons)
        row = dict(A_["cfg"], selection_mean_ho_f1=float(np.mean(A_["ho_f1"])),
                   fold_ho_f1=A_["ho_f1"], fold_train_f1=A_["train_f1"], fold_thresholds=A_["thr"],
                   oof_timed_f1=float(st["f1"][0]), oof_precision=float(st["precision"][0]),
                   oof_recall=float(st["recall"][0]), oof_contest_f1=float(st["contest_f1"][0]),
                   oof_video_auc=float(NC.L.auc(A_["vs"], lab)),
                   M1_delta=m1["delta"], M1_delta_ci=m1["delta_ci"], M1_oauc_pos=m1["oauc_pos"],
                   M1_oauc_neg=m1["oauc_neg"])
        log_rows.append(row)
    best = OrderedDict()
    for arm in C.ARMS:
        rows = [(i, r) for i, r in enumerate(log_rows) if r["arm"] == arm]
        bi, br = max(rows, key=lambda x: (x[1]["selection_mean_ho_f1"], -x[0]))
        best[arm] = bi  # index into keys / log_rows
        log(f"arm {arm}: selected {json.dumps({k: br[k] for k in ['scorer','L2','T_ref_s','m','pool_n','persist_L'] if k in br})} "
            f"sel F1 {br['selection_mean_ho_f1']:.3f} M1 {br['M1_delta']:.3f} {br['M1_delta_ci']}")

    json.dump(dict(protocol=dict(folds=5, stratified=True, shuffle=True, random_state=SEED_CV,
                                 selection="max mean over 5 held-out folds of timed F1 (first maximiser)",
                                 n_configs_total=len(log_rows)),
                   fixed_time=dict(per_fold=fixed_info, fold_mean_ho_f1=fixed_f1,
                                   pooled_oof_f1=float(NC.f1_stats(fixed_alarm, lab, ons)["f1"])),
                   configs=log_rows),
              open(os.path.join(C.RES, "cv_log.json"), "w", encoding="utf-8"), indent=1, default=float)

    # ---- evaluation rows of the selected configs on the OOF predictions
    sel_rows = OrderedDict()
    for arm, bi in best.items():
        A_ = acc[keys[bi]]
        ev = NC.evaluate_arm(arm, "CV-OOF", A_["alarm"][None], [A_["S"]], ctx)
        ev["cfg"] = A_["cfg"]
        sel_rows[arm] = ev
        log(f"OOF eval {arm}: timed F1 {ev['timed']['f1']:.3f}, M1 delta {ev['M1']['delta']:.3f} "
            f"{ev['M1']['delta_ci']}, M3 vs fixed {ev['M3_vs_fixed']['diff']:.3f} {ev['M3_vs_fixed']['diff_ci']}")
    json.dump(dict(selected={a: log_rows[i] for a, i in best.items()}, rows=sel_rows,
                   fixed_oof=dict(timed_f1=float(NC.f1_stats(fixed_alarm, lab, ons)["f1"]), per_fold=fixed_info)),
              open(os.path.join(C.RES, "cv_selected.json"), "w", encoding="utf-8"), indent=1, default=float)

    # ---- GATE (CORE arm, out-of-fold predictions only)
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
                selected_config=acc[keys[best["core"]]]["cfg"],
                note="Gate on out-of-fold predictions of the 400 training videos. Test not scored in this step.")
    json.dump(gate, open(os.path.join(C.RES, "gate.json"), "w", encoding="utf-8"), indent=1, default=float)
    log(f"GATE: {'PASS' if passed else 'FAIL'} | M1 delta CI low {m1_lo:.3f} (need > 0) | "
        f"timed F1 diff {m3['diff']:.3f} {m3['diff_ci']} (need > 0)")


if __name__ == "__main__":
    main()
