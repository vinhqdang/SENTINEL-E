"""Paper B supplementary checks: metadata baselines, scene-cluster permutation test, coarse-cut first-frame probe.

Outputs results/audit/meta_baselines.json. Run with: python3 -I audit_meta.py

1. Metadata baselines. Duration (OpenCV frame count / fps) and the night indicator. The sign of each
   score is fixed on the 400 training videos; the test split is scored once with no further tuning.
   A 95% bootstrap interval over test videos (2000 resamples, seed 0) is reported for the test AUC.
2. Scene-cluster purity under label permutation (cut 0.10, the main cut). Clusters are fixed; labels are
   permuted 1000 times (seed 0) and the number of pure clusters with at least three videos is compared
   with the observed count.
3. Coarser scene cuts. Frame-0 linear probe (class-balanced L2 logistic regression, as in audit_c1) with
   five-fold GroupKFold over all 500 videos, the clusters at each cut as groups, and C chosen per outer
   fold by four-fold inner GroupKFold on the training folds only (mean inner AUC).
"""
import json
import os
import sys

CODE = "/home/user/SENTINEL-E/mva2027/paperB/code"
if CODE not in sys.path:
    sys.path.insert(0, CODE)

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import lib as L
import audit_common as A

OUT = os.path.join(A.RES, "meta_baselines.json")
rng_seed = 0


def boot_ci_auc(y, s, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        vals.append(roc_auc_score(yy, s[idx]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def oriented(score, y, tr, te):
    a_tr = roc_auc_score(y[tr], score[tr])
    sgn = 1.0 if a_tr >= 0.5 else -1.0
    s = sgn * score
    return {
        "orientation": "higher score = positive" if sgn > 0 else "lower score = positive",
        "train_auc": float(roc_auc_score(y[tr], s[tr])),
        "test_auc": float(roc_auc_score(y[te], s[te])),
        "test_auc_ci95": boot_ci_auc(y[te], s[te]),
    }


def part1_metadata(meta_videos):
    split = np.array([v["split"] for v in meta_videos])
    y = np.array([bool(v["label"]) for v in meta_videos])
    tr = split == "train"
    te = split == "test"
    dur = np.array([v["opencv_frame_count"] / v["opencv_fps"] for v in meta_videos], float)
    night = np.array([v["time_of_day"] == "night" for v in meta_videos], float)
    return {
        "n_train": int(tr.sum()), "n_test": int(te.sum()),
        "duration_s_median_all": float(np.median(dur)),
        "duration_s_median_pos": float(np.median(dur[y])),
        "duration_s_median_neg": float(np.median(dur[~y])),
        "duration_only": oriented(-dur, y, tr, te),
        "night_indicator_only": oriented(night, y, tr, te),
    }


def part2_permutation(yv, Z):
    cl = A.clusters(Z, A.MAIN_CUT)
    labs, counts = np.unique(cl, return_counts=True)
    big = labs[counts >= 3]

    def pure_count(lbl):
        n = 0
        for c in big:
            mm = lbl[cl == c]
            if mm.all() or (~mm).all():
                n += 1
        return n

    obs = pure_count(yv)
    rng = np.random.default_rng(rng_seed)
    perm = np.array([pure_count(rng.permutation(yv)) for _ in range(1000)])
    return {
        "cut": A.MAIN_CUT,
        "n_clusters": int(len(labs)),
        "n_singletons": int((counts == 1).sum()),
        "n_clusters_size_ge3": int(len(big)),
        "n_videos_in_clusters_size_ge3": int(counts[counts >= 3].sum()),
        "pure_size_ge3_observed": int(obs),
        "pure_size_ge3_permutation_mean": float(perm.mean()),
        "pure_size_ge3_permutation_p95": float(np.percentile(perm, 95)),
        "permutation_p_ge_observed": float(np.mean(perm >= obs)),
        "n_permutations": 1000,
    }


def probe_fold_auc(X, yv, g):
    oof = np.zeros(len(yv))
    folds = []
    for trn, tst in GroupKFold(5).split(X, yv, g):
        best = None
        for C in A.GRID_C:
            aucs = []
            for itr, ite in GroupKFold(4).split(X[trn], yv[trn], g[trn]):
                yt = yv[trn][ite]
                if len(np.unique(yt)) < 2:
                    continue
                s = A.fit_score(X[trn][itr], yv[trn][itr], C, X[trn][ite])
                aucs.append(roc_auc_score(yt, s))
            m = float(np.mean(aucs))
            if best is None or m > best[0]:
                best = (m, C)
        s = A.fit_score(X[trn], yv[trn], best[1], X[tst])
        oof[tst] = s
        folds.append({"auc": float(roc_auc_score(yv[tst], s)), "C": best[1]})
    fa = np.array([f["auc"] for f in folds])
    return {
        "fold_auc_mean": float(fa.mean()),
        "fold_auc_sd": float(fa.std(ddof=0)),
        "pooled_auc": float(roc_auc_score(yv, oof)),
        "chosen_C": [f["C"] for f in folds],
    }


def part3_coarse(FE, yv, Z):
    out = {}
    for cut in [0.10, 0.20, 0.30, 0.40, 0.50]:
        g = A.clusters(Z, cut)
        row = {"n_groups": int(len(np.unique(g)))}
        for mod in A.MODS:
            X = np.vstack([r["_F"][0] for r in A.ff_fe(FE[mod])]).astype(np.float64)
            row[mod] = probe_fold_auc(X, yv, g)
        out[f"cut_{cut:.2f}"] = row
        print("cut", cut, row["n_groups"], {m: round(row[m]["fold_auc_mean"], 3) for m in A.MODS}, flush=True)
    return out


def main():
    meta = json.load(open(L.META, encoding="utf-8"))["videos"]
    res = {"source": "mivia_meta.json; cached features; no test-set tuning",
           "part1_metadata": part1_metadata(meta)}
    print("metadata done", flush=True)

    V, FE, yv, onset, tr, te = A.env()
    assert [v["name"] for v in V] == [v["video"] for v in meta], "video order mismatch"
    S = A.scene_desc(FE)
    Z = A.scene_linkage(S)
    G = S @ S.T
    np.fill_diagonal(G, -np.inf)
    res["one_nn_agreement_all500"] = float(np.mean(yv[G.argmax(1)] == yv))
    res["part2_permutation"] = part2_permutation(yv, Z)
    print("permutation done", flush=True)
    res["part3_coarse_cut_frame0_probe"] = part3_coarse(FE, yv, Z)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
