"""Figure for Paper B: trend-robust controls against the label budget k.

Reads results/audit/null_controls.json (no recomputation) and writes figs/fig_trend_vs_k.png
(relative to the paperB directory). Run with: python3 -I audit_trend_fig.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PB = "/home/user/SENTINEL-E/mva2027/paperB"
SRC = os.path.join(PB, "results", "audit", "null_controls.json")
DST = os.path.join(PB, "figs", "fig_trend_vs_k.png")

ARMS = [
    ("Delta SigLIP (C3)", "Delta SigLIP", "#0072B2", "-"),
    ("Delta DINOv2 (C3)", "Delta DINOv2", "#D55E00", "-"),
    ("LP SigLIP", "Full SigLIP probe", "#555555", "--"),
]


def rows_for(d, prefix):
    out = {}
    for r in d["rows"]:
        if r.get("k") is None:
            continue
        if r["name"].startswith(prefix + " (k=") or r["name"] == f"{prefix} (k={r['k']})":
            out[r["k"]] = r
    return out


def main():
    d = json.load(open(SRC, encoding="utf-8"))
    ks = [5, 10, 20, 50, 100, 200]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5), sharex=True)
    for key, label, col, ls in ARMS:
        rows = {}
        for r in d["rows"]:
            k = r.get("k")
            if k is None:
                continue
            if r["name"].startswith(key + " (k=") or (key == "LP SigLIP" and r["name"].startswith("LP SigLIP (k=")):
                rows[k] = r
        if key.startswith("Delta"):
            rows = {k: r for k, r in rows.items()}
        m1 = [rows[k]["M1"]["delta"] for k in ks]
        m1lo = [rows[k]["M1"]["delta_ci"][0] for k in ks]
        m1hi = [rows[k]["M1"]["delta_ci"][1] for k in ks]
        df = [rows[k]["M3_vs_fixed"]["diff"] for k in ks]
        dflo = [rows[k]["M3_vs_fixed"]["diff_ci"][0] for k in ks]
        dfhi = [rows[k]["M3_vs_fixed"]["diff_ci"][1] for k in ks]
        ax[0].plot(ks, m1, ls, color=col, marker="o", ms=3, label=label)
        ax[0].fill_between(ks, m1lo, m1hi, color=col, alpha=0.12, lw=0)
        ax[1].plot(ks, df, ls, color=col, marker="o", ms=3, label=label)
        ax[1].fill_between(ks, dflo, dfhi, color=col, alpha=0.12, lw=0)
    for a in ax:
        a.axhline(0, color="black", lw=0.7)
        a.set_xscale("log")
        a.set_xticks(ks)
        a.set_xticklabels([str(k) for k in ks])
        a.set_xlabel("labelled videos per class, k")
        a.tick_params(labelsize=7)
        a.grid(alpha=0.2, lw=0.5)
    ax[0].set_ylabel("M1 contrastive onset AUC gain", fontsize=8)
    ax[1].set_ylabel("M3 timed F1 minus fixed-time alarm", fontsize=8)
    ax[0].set_title("(a) M1 against pseudo-onsets", fontsize=8)
    ax[1].set_title("(b) M3 paired difference from fixed-time alarm", fontsize=8)
    ax[0].legend(fontsize=6.5, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(DST, dpi=300)
    print("wrote", DST)


if __name__ == "__main__":
    main()
