#!/usr/bin/env python3
"""Paper B reporting: summaries over draws, paired bootstrap CIs over the 100 test videos,
crossover k, subgroup tables, figures and results JSON. Reads only cached draw records."""
import sys, os, json, pickle, hashlib, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import lib as L
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = "/home/user/SENTINEL-E/mva2027/paperB/results"
FIG = f"{RES}/figs"
os.makedirs(FIG, exist_ok=True)
B_BOOT = 1000
SEED = 2027
METHODS = ["lp_siglip", "lp_dino", "lp_r2p1d", "clap_siglip", "tip_siglip", "wise_siglip"]
NAMES = {"lp_siglip": "Linear probe (SigLIP)", "lp_dino": "Linear probe (DINOv2 CLS)",
         "lp_r2p1d": "Linear probe (R(2+1)D)", "clap_siglip": "CLAP-style text-init probe (SigLIP)",
         "tip_siglip": "Tip-Adapter-F-lite cache (SigLIP)", "wise_siglip": "WiSE-FT-style interp. (SigLIP)"}


def load_method(m):
    recs = []
    for k in L.K_SHOT:
        p = f"{L.CACHE}/draws_{m}_k{k}.pkl"
        if os.path.exists(p):
            recs.append((k, pickle.load(open(p, "rb"))))
    return recs


def fin(x):
    x = np.asarray(x, float)
    return float(np.nanmean(x)), float(np.nanstd(x, ddof=1)) if np.sum(np.isfinite(x)) > 1 else np.nan


def boot_idx(n, B, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(B, n))


def main():
    zs = pickle.load(open(f"{L.CACHE}/zs_record.pkl", "rb"))
    Bt_zs = zs["bundle_cal"]; Bt_zs0 = zs["bundle_zs0"]
    nT = len(Bt_zs.lab)
    IDX = boot_idx(nT, B_BOOT, SEED)
    # bootstrap of the zero-shot arms (single fixed head, fixed theta)
    def boot_single(Bundle, theta):
        auc_b, f1_b = np.empty(B_BOOT), np.empty(B_BOOT)
        for b in range(B_BOOT):
            s = Bundle.sub(IDX[b])
            auc_b[b] = L.auc(s.vmax, s.lab)
            f1_b[b] = L.sweep(s, [theta])["F1"][0]
        return auc_b, f1_b
    zs_boot = boot_single(Bt_zs, zs["zs_cal"]["theta"])
    zs0_boot = boot_single(Bt_zs0, 0.0)

    summary = {"zero_shot_calibrated": {}, "zero_shot_zero_label": {}, "probes": {}}
    def point(m):
        return {k: float(m[k]) for k in ["AUC_v", "AUC_f", "F1", "P", "R", "TP", "FP", "FN", "F1c", "Dnorm",
                                          "delay_median", "delay_mean", "FPR", "opt_F1", "F1_gap_opt_minus_train"]}
    summary["zero_shot_calibrated"] = dict(point(zs["zs_cal"]), n=zs["zs_cal"]["n"], theta=zs["zs_cal"]["theta"],
                                           train_F1=zs["zs_cal"]["train_F1"], train_FPR=zs["zs_cal"]["train_FPR"],
                                           AUC_v_ci=list(np.nanpercentile(zs_boot[0], [2.5, 97.5])),
                                           F1_ci=list(np.nanpercentile(zs_boot[1], [2.5, 97.5])),
                                           subgroups=zs["zs_cal"]["subgroups"])
    summary["zero_shot_zero_label"] = dict(point(zs["zs0"]), n=1, theta=0.0,
                                           AUC_v_ci=list(np.nanpercentile(zs0_boot[0], [2.5, 97.5])),
                                           F1_ci=list(np.nanpercentile(zs0_boot[1], [2.5, 97.5])),
                                           subgroups=zs["zs0"]["subgroups"])

    per = {}          # (method, k) -> dict of arrays over draws, plus bootstrap arrays
    for m in METHODS:
        for k, recs in load_method(m):
            if len(recs) == 0:
                continue
            bt = []
            auc_b = np.zeros(B_BOOT); f1_b = np.zeros(B_BOOT)
            for r in recs:
                Bt = r["bundle"]
                for b in range(B_BOOT):
                    s = Bt.sub(IDX[b])
                    auc_b[b] += L.auc(s.vmax, s.lab)
                    f1_b[b] += L.sweep(s, [r["theta"]])["F1"][0]
            auc_b /= len(recs); f1_b /= len(recs)
            keys = ["AUC_v", "AUC_f", "F1", "P", "R", "F1c", "Dnorm", "delay_median", "delay_mean", "FPR",
                    "opt_F1", "F1_gap_opt_minus_train", "oof_F1", "oof_AUC_v", "oof_FPR", "theta", "n"]
            row = {"n_draws": len(recs), "hyper_per_draw": [r["hyper"] for r in recs],
                   "n_per_draw": [r["n"] for r in recs], "per_draw": {}}
            for key in keys:
                vals = [float(r[key]) for r in recs]
                mu, sd = fin(vals)
                row[key] = {"mean": mu, "sd": sd}
            row["AUC_v_boot_ci"] = list(np.nanpercentile(auc_b, [2.5, 97.5]))
            row["F1_boot_ci"] = list(np.nanpercentile(f1_b, [2.5, 97.5]))
            row["AUC_v_boot_mean"] = auc_b; row["F1_boot_mean"] = f1_b
            sg = {}
            for name in ["static", "dynamic", "day", "night"]:
                sg[name] = {}
                for key in ["AUC_v", "F1", "delay_median"]:
                    sg[name][key] = fin([r["subgroups"][name][key] for r in recs])
                sg[name]["n_pos"] = recs[0]["subgroups"][name]["n_pos"]
                sg[name]["n_neg"] = recs[0]["subgroups"][name]["n_neg"]
            row["subgroups"] = sg
            row["calibration_per_draw"] = {"train_theta": [float(r["theta"]) for r in recs],
                                           "test_opt_theta": [float(r["opt_theta"]) for r in recs],
                                           "train_OOF_FPR": [float(r["oof_FPR"]) for r in recs],
                                           "test_FPR_at_train_theta": [float(r["FPR"]) for r in recs]}
            row["train_ids_example_draw0"] = recs[0]["train_ids"]
            per[(m, k)] = row

    # crossover: paired bootstrap difference (probe mean over draws) - (zero-shot calibrated)
    cross = {}
    for m in METHODS:
        cross[m] = {}
        for k in L.K_SHOT:
            if (m, k) not in per:
                continue
            row = per[(m, k)]
            for metric, zb, pb in [("AUC_v", zs_boot[0], row["AUC_v_boot_mean"]), ("F1", zs_boot[1], row["F1_boot_mean"])]:
                d_point = row[metric]["mean"] - (summary["zero_shot_calibrated"][metric] if metric in summary["zero_shot_calibrated"] else np.nan)
                diff_b = pb - zb
                lo, hi = np.nanpercentile(diff_b, [2.5, 97.5])
                cross[m].setdefault(k, {})[metric] = dict(diff=float(d_point), ci=[float(lo), float(hi)])
    cross_k = {}
    for m in METHODS:
        if m not in cross:
            continue
        cross_k[m] = {}
        for metric in ["AUC_v", "F1"]:
            ks = sorted(cross[m].keys())
            first_pos = next((k for k in ks if cross[m][k][metric]["diff"] > 0), None)
            first_sig = next((k for k in ks if cross[m][k][metric]["ci"][0] > 0), None)
            cross_k[m][metric] = dict(first_k_mean_above_zs=first_pos, first_k_CI_excludes_zs=first_sig)

    # ---------------- figures
    styles = {"lp_siglip": ("tab:blue", "-", "o"), "lp_dino": ("tab:green", "-", "s"),
              "lp_r2p1d": ("tab:purple", "-", "^"), "clap_siglip": ("tab:orange", "--", "D"),
              "tip_siglip": ("tab:red", "--", "v"), "wise_siglip": ("tab:brown", "--", "P")}
    for metric, fname, ylab, zsval in [("AUC_v", "auc_vs_k.png", "video AUC", summary["zero_shot_calibrated"]["AUC_v"]),
                                       ("F1", "f1_vs_k.png", "video F1 (protocol, tol. 2 s)", summary["zero_shot_calibrated"]["F1"])]:
        fig, ax = plt.subplots(figsize=(4.6, 3.1))
        for m in METHODS:
            ks = [k for k in L.K_SHOT if (m, k) in per]
            if not ks:
                continue
            mu = [per[(m, k)][metric]["mean"] for k in ks]
            sd = [per[(m, k)][metric]["sd"] for k in ks]
            c, ls_, mk = styles[m]
            ax.errorbar(ks, mu, yerr=sd, color=c, ls=ls_, marker=mk, ms=3.5, lw=1.1, capsize=2, label=NAMES[m])
        ax.axhline(zsval, color="k", ls=":", lw=1.1, label="zero-shot SigLIP (train-calibrated)")
        ax.set_xscale("log"); ax.set_xticks(L.K_SHOT); ax.set_xticklabels([str(k) for k in L.K_SHOT])
        ax.set_xlabel("labelled videos per class, k"); ax.set_ylabel(ylab)
        ax.grid(alpha=0.25, lw=0.5)
        ax.legend(fontsize=5.2, frameon=False, loc="best")
        fig.tight_layout()
        fig.savefig(f"{FIG}/{fname}", dpi=300)
        plt.close(fig)

    out = dict(prompts_sha256=hashlib.sha256(open(f"{L.CACHE}/prompts.sha256").read().split()[0].encode()).hexdigest()
               if False else open(f"{L.CACHE}/prompts.sha256").read().split()[0],
               protocol=dict(onset_tolerance_s=L.ONSET_TOL, contest_window_s=list(L.CONT), contest_Tmax_s=10.0,
                             ngrid_samples=L.NGRID, ctx_seconds=L.CTX_SEC, c_grid=L.C_GRID, k_shot=L.K_SHOT,
                             n_draws=L.N_DRAWS, bootstrap=B_BOOT, bootstrap_seed=SEED),
               zero_shot=summary, probes={f"{m}|k={k}": {kk: vv for kk, vv in row.items()
                                                       if kk not in ("AUC_v_boot_mean", "F1_boot_mean")}
                                          for (m, k), row in per.items()},
               crossover={"diff_vs_zero_shot_calibrated": cross, "crossover_k": cross_k})
    # bootstrap diagnostic: zero-shot oracle and zero-label F1 point values
    with open(f"{RES}/paperB_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o))
    pickle.dump(per, open(f"{L.CACHE}/per_summary.pkl", "wb"))
    print("written", f"{RES}/paperB_results.json")
    print("crossover:", json.dumps(cross_k, indent=1))


if __name__ == "__main__":
    main()
