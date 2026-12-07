#!/usr/bin/env python3
"""Figures for the scene-shortcut audit (PNG, 300 dpi) from results/audit/*.json."""
import sys, json, os
sys.path.insert(0, "/home/user/SENTINEL-E/mva2027/paperB/code")
from audit_common import RES, FIG, K, MODS
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "figure.dpi": 300})
COL = {"full": "#1f77b4", "ff": "#d62728", "delta": "#2ca02c"}
LAB = {"full": "full probe (LP)", "ff": "first-frame probe", "delta": "delta probe (C3)"}


def curve(arms, name, metric):
    mu, sd = [], []
    for k in K:
        d = arms[name][str(k)][metric]
        mu.append(d["mean"] if metric == "AUC_v" else d["mean"])
        sd.append(d["sd"])
    return np.array(mu), np.array(sd)


def fig_curves(arms, metric, ylabel, fname, title_suffix):
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.6), sharey=True)
    for ax, mod in zip(axes, MODS):
        for key, arm in [("full", f"lp_{mod}"), ("ff", f"ff_{mod}"), ("delta", f"delta_{mod}")]:
            if metric == "onset":
                mu, sd = curve(arms, arm, "onset_mean_per_draw")
            else:
                mu, sd = curve(arms, arm, "AUC_v")
            ax.plot(K, mu, marker="o", ms=3, lw=1.3, color=COL[key], label=LAB[key])
            ax.fill_between(K, mu - sd, mu + sd, color=COL[key], alpha=0.15, lw=0)
        ax.axhline(0.5, color="0.5", lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.set_xticks(K); ax.set_xticklabels([str(k) for k in K])
        ax.set_xlabel("k (positives = negatives = k)")
        ax.set_title({"siglip": "SigLIP-B/16", "dino": "DINOv2-S"}[mod], fontsize=8)
    axes[0].set_ylabel(ylabel)
    axes[1].legend(loc="lower right", fontsize=7)
    fig.suptitle(title_suffix, fontsize=8, y=1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname), dpi=300)
    plt.close(fig)


def fig_purity(c1, fname):
    cuts = ["0.05", "0.1", "0.15"]
    cr = c1["scenes"]["clusters_by_cut"]
    p = [cr[c]["purity_overall"] for c in cuts]
    q = [cr[c]["pure_ge3_frac"] for c in cuts]
    x = np.arange(len(cuts)); w = 0.36
    fig, ax = plt.subplots(figsize=(4.2, 2.5))
    b1 = ax.bar(x - w / 2, p, w, color="#4c72b0", label="label purity (all videos)")
    b2 = ax.bar(x + w / 2, q, w, color="#dd8452", label="clusters with >=3 videos that are pure")
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.01, f"{r.get_height():.2f}",
                    ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x); ax.set_xticklabels([f"cut {c}" for c in cuts])
    ax.set_ylim(0, 1.12); ax.set_ylabel("fraction")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname), dpi=300)
    plt.close(fig)


def main():
    arms = json.load(open(f"{RES}/c2_arms.json"))["arms"]
    c1 = json.load(open(f"{RES}/c1_shortcut.json"))
    fig_curves(arms, "AUC_v", "test video AUC", "fig_i_video_auc_vs_k.png",
               "Video AUC (protocol score) vs k: full probe, first-frame probe, delta probe; shaded = sd over 10 draws")
    fig_curves(arms, "onset", "within-video onset AUC", "fig_ii_onset_auc_vs_k.png",
               "Within-video onset AUC (positives, onset >= 4 s) vs k; shaded = sd over 10 draws")
    fig_purity(c1, "fig_iii_scene_purity.png")
    print("figures written to", FIG, flush=True)


if __name__ == "__main__":
    main()
