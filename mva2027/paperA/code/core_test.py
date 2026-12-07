#!/usr/bin/env python3
"""CORE: final fit on all 400 training videos with the CV-frozen configs, then ONE scoring of the 100 test videos.

Run: python3 -I /home/user/SENTINEL-E/mva2027/paperA/code/core_test.py
Refuses to run unless results/core/gate.json has passed == true, and refuses to rerun when test.json exists.
Writes results/core/test.json, results/core/chosen_config.json; model weights go to the cache directory.
Thresholds (CORE and ablations) and t0 (fixed-time alarm) are chosen on the 400 training videos only.
"""
import os
import sys
import json

sys.path.insert(0, "/home/user/SENTINEL-E/mva2027/paperA/code")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import core_lib as C  # noqa: E402
import null_controls as NC  # noqa: E402

torch.set_num_threads(2)
MODEL_DIR = "/home/user/mva_cache/paperA/core"


def boot_ci(vals):
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    gate_p = os.path.join(C.RES, "gate.json")
    gate = json.load(open(gate_p, encoding="utf-8"))
    if not gate["passed"]:
        print("GATE FAILED on CV out-of-fold predictions: test set NOT scored.")
        return
    out_p = os.path.join(C.RES, "test.json")
    if os.path.exists(out_p):
        raise SystemExit("test.json already exists: the test split is scored once; refusing to rerun.")
    sel = json.load(open(os.path.join(C.RES, "cv_selected.json"), encoding="utf-8"))["selected"]

    D = C.load_all()
    trI, teI = C.tr_idx(D), C.te_idx(D)
    lab_tr, ons_tr, dur_tr = D["lab"][trI], D["ons"][trI], D["dur"][trI]
    lab_te, ons_te, dur_te = D["lab"][teI], D["ons"][teI], D["dur"][teI]
    times_tr = [D["times"][v] for v in trI]
    times_te = [D["times"][v] for v in teI]
    assert len(teI) == 100 and len(trI) == 400

    # fixed-time alarm: t0 from the 400 training videos
    nulls = NC.null_arms(times_tr, lab_tr, ons_tr, times_te)
    fixed_te = nulls["fixed"]["alarm"]
    ctx = NC.make_ctx(times_te, lab_te, ons_te, dur_te, list(ons_tr[lab_tr]))
    ctx["alarm_fixed"] = fixed_te[None]
    idx = ctx["idx"]

    rows, frozen = [], {}
    rows.append(NC.evaluate_arm("Fixed-time alarm (t0 from train)", "test", fixed_te[None], None, ctx))
    rows[-1]["t0_train"] = nulls["fixed"]["theta"]
    rows[-1]["train_f1"] = nulls["fixed"]["train_f1"]

    series_te = {}
    for arm in C.ARMS:
        cfg = sel[arm]
        mode, within, kind = cfg["mode"], cfg["within_negatives"], cfg["scorer"]
        lam, tref, m = cfg["L2"], cfg["T_ref_s"], cfg["m"]
        n, L = cfg["pool_n"], cfg["persist_L"]
        pkey_t = tref if tref is not None else 1.0
        prep = C.prepare(D, trI, pkey_t, mode, seed=0)
        net, s = C.fit(D, prep, kind, within, lam, m, seed=0)
        _, FL_tr = C.frame_logits_all(D, net, s, pkey_t, mode, m, vids=trI)
        S_tr, A_tr, _ = C.split_series(FL_tr, D, trI, n, L)
        th, f_tr = C.choose_theta(times_tr, A_tr, lab_tr, ons_tr)
        _, FL_te = C.frame_logits_all(D, net, s, pkey_t, mode, m, vids=teI)
        S_te, A_te, vs_te = C.split_series(FL_te, D, teI, n, L)
        al_te = C.alarms(times_te, A_te, th)
        torch.save(dict(state=net.state_dict(), s=s, cfg=cfg, theta=th), os.path.join(MODEL_DIR, f"final_{arm}.pt"))
        frozen[arm] = dict(cfg=cfg, theta_train=th, train_timed_f1=f_tr, scale_s=s)
        ev = NC.evaluate_arm(arm, "test", al_te[None], [S_te], ctx)
        ev["video_auc"] = float(NC.L.auc(vs_te, lab_te))
        ev["video_auc_ci"] = boot_ci([NC.L.auc(vs_te[idx[r]], lab_te[idx[r]]) for r in range(idx.shape[0])])
        ev["timed_f1_ci"] = boot_ci(NC.f1_resampled(al_te[None], lab_te, ons_te, idx))
        ev["theta"] = th
        ev["cfg"] = cfg
        rows.append(ev)
        series_te[arm] = (al_te, S_te, vs_te)
        print(f"{arm}: theta {th:.4f} test timed F1 {ev['timed']['f1']:.3f} M1 {ev['M1']['delta']:.3f} "
              f"dF1 vs fixed {ev['M3_vs_fixed']['diff']:.3f} {ev['M3_vs_fixed']['diff_ci']} vAUC {ev['video_auc']:.3f}",
              flush=True)

    # signed delay, error types and per-group breakdowns for CORE and the fixed-time alarm
    def delays(al):
        pos = lab_te
        has = np.isfinite(al)
        d_all = (al - ons_te)[pos & has]
        tp = pos & has & (al >= ons_te - NC.TOL)
        d_tp = (al - ons_te)[tp]
        return dict(n_alarm_pos=int((pos & has).sum()), n_tp=int(tp.sum()),
                    tp_signed_delay_median=float(np.median(d_tp)) if d_tp.size else None,
                    tp_signed_delay_mean=float(d_tp.mean()) if d_tp.size else None,
                    alarmed_pos_signed_delay_median=float(np.median(d_all)) if d_all.size else None,
                    early_alarm_pos=int((pos & has & (al < ons_te - NC.TOL)).sum()),
                    false_alarm_neg=int((~pos & has).sum()), no_alarm_pos=int((pos & ~has).sum()))

    def group_f1(al, mask_pos):
        sub = (~lab_te) | mask_pos
        st = NC.f1_stats(al[sub], lab_te[sub], ons_te[sub])
        return dict(f1=float(st["f1"]), precision=float(st["precision"]), recall=float(st["recall"]),
                    n_pos=int((lab_te & mask_pos).sum()), n_neg=int((~lab_te).sum()))

    breakdown = {}
    for name, al in [("fixed", fixed_te)] + [(a, series_te[a][0]) for a in ["core"]]:
        breakdown[name] = dict(delay=delays(al),
                               static=group_f1(al, D["typ"][teI] == "static"),
                               dynamic=group_f1(al, D["typ"][teI] == "dynamic"),
                               day=group_f1(al, D["tod"][teI] == "day"),
                               night=group_f1(al, D["tod"][teI] == "night"))

    result = dict(gate=gate, n_test=int(len(teI)), n_test_pos=int(lab_te.sum()),
                  n_boot=NC.N_BOOT, rows=rows, breakdown=breakdown, frozen=frozen,
                  fixed_t0_train=nulls["fixed"]["theta"])
    json.dump(result, open(out_p, "w", encoding="utf-8"), indent=1, default=float)
    json.dump(frozen, open(os.path.join(C.RES, "chosen_config.json"), "w", encoding="utf-8"), indent=1, default=float)
    print("test scored once; wrote test.json and chosen_config.json", flush=True)


if __name__ == "__main__":
    main()
