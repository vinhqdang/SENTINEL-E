#!/usr/bin/env python3
"""C1 shortcut audit (SigLIP and DINOv2).

(1) first-frame probe and pre-onset-only probe, video level:
    5-fold CV AUC on train (C chosen by inner 4-fold CV inside each outer fold, train-only),
    train->test AUC (C chosen by 5-fold CV on train, refit on all train, scored once on test).
(2) scene clusters on the median-DINO-CLS descriptor (average linkage, cosine), cuts 0.05/0.10/0.15.
(3) per-prompt zero-shot SigLIP AUC on train (max over frames and mean over frames).
Output: results/audit/c1_shortcut.json
"""
import sys, json
sys.path.insert(0, "/home/user/SENTINEL-E/mva2027/paperB/code")
from audit_common import *  # noqa


def select_C(Xa, ya, folds, seed=1):
    skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
    cs = {}
    for C in GRID_C:
        aucs = []
        for ia, ib in skf.split(Xa, ya):
            s = fit_score(Xa[ia], ya[ia], C, Xa[ib])
            aucs.append(L.auc(s, ya[ib]))
        cs[C] = float(np.nanmean(aucs))
    best = max(GRID_C, key=lambda c: cs[c])
    return best, cs


def probe_block(Xv, ids_tr, ids_te, y):
    """Xv: dict global id -> feature vector. Returns CV and train->test numbers."""
    Xtr = np.array([Xv[i] for i in ids_tr], np.float64)
    ytr = y[ids_tr].astype(float)
    Xte = np.array([Xv[i] for i in ids_te], np.float64)
    yte = y[ids_te].astype(float)
    outer = StratifiedKFold(5, shuffle=True, random_state=0)
    fold_auc, oof, chosen = [], np.zeros(len(ids_tr)), []
    for a, b in outer.split(Xtr, ytr):
        C, _ = select_C(Xtr[a], ytr[a], folds=4)
        s = fit_score(Xtr[a], ytr[a], C, Xtr[b])
        oof[b] = s
        fold_auc.append(L.auc(s, ytr[b]))
        chosen.append(C)
    Cf, cs_full = select_C(Xtr, ytr, folds=5)
    s_te = fit_score(Xtr, ytr, Cf, Xte)
    return dict(
        n_train=int(len(ids_tr)), n_train_pos=int(ytr.sum()),
        n_test=int(len(ids_te)), n_test_pos=int(yte.sum()),
        cv_fold_auc=[float(x) for x in fold_auc],
        cv_auc_mean=float(np.mean(fold_auc)), cv_auc_sd=float(np.std(fold_auc, ddof=1)),
        cv_auc_pooled_oof=float(L.auc(oof, ytr)),
        cv_chosen_C=[float(c) for c in chosen],
        full_train_C=float(Cf), full_train_cv_auc_by_C={str(c): v for c, v in cs_full.items()},
        test_auc=float(L.auc(s_te, yte)),
    )


def main():
    V, FE, y, onset, tr, te = env()
    ctx = text_ctx()
    out = {"definitions": {
        "first_frame_probe": "logistic (lib.fit_lp, class-balanced, unpenalised bias, L2 on weights) on the "
                             "frame-0 L2-normalised embedding; one row per video; video score = frame-0 score",
        "pre_onset_probe": "features = mean of normalised embeddings over pre-onset frames. Positives with "
                           "onset>=4 s: frames t<onset-2 s. Negatives: frames t<(median train positive onset)-2 s "
                           "(first frame used if empty). Only positives with onset>=4 s and all negatives used.",
        "selection": "C in {0.1,1,10,100,1000}; outer 5-fold stratified CV on train (seed 0), inner 4-fold "
                     "stratified CV (seed 1) for C; train->test uses 5-fold CV on train for C, refit on all "
                     "train, one test evaluation.",
        "scene_descriptor": "per-video temporal median of L2-normalised DINOv2-S CLS, re-normalised; "
                            "average-linkage hierarchical clustering with cosine distance, fcluster distance cut",
        "purity_overall": "sum over clusters of max(#pos,#neg) / #videos",
        "pure_ge3": "fraction of clusters with >=3 videos whose members all share one label",
        "one_nn_agreement": "fraction of videos whose nearest other video (cosine on scene descriptor) "
                            "has the same label (all 500 videos)",
        "test_to_train_1nn": "for each test video, label agreement with its nearest TRAIN video",
    }}

    # ---------------------------------------------------------------- (1) probes
    med_pos_onset = float(np.median(onset[tr][y[tr]]))
    out["median_train_positive_onset_s"] = med_pos_onset
    probes = {}
    for mod in MODS:
        F = FE[mod]
        ff = {i: F[i]["X"][0] for i in range(len(V))}
        use_pre = lambda i: (not y[i]) or onset[i] >= MIN_ONSET
        pre = {}
        for i in range(len(V)):
            t = F[i]["t"]; X = F[i]["X"]
            cut = (onset[i] - L.ONSET_TOL) if y[i] else (med_pos_onset - L.ONSET_TOL)
            m = t < cut
            if not m.any():
                m = np.zeros(len(t), bool); m[0] = True
            pre[i] = X[m].mean(0)
        tr_use = np.array([i for i in tr if use_pre(i)])
        te_use = np.array([i for i in te if use_pre(i)])
        probes[mod] = {
            "first_frame": probe_block(ff, tr, te, y),
            "pre_onset": probe_block(pre, tr_use, te_use, y),
        }
        print(mod, "first-frame", {k: probes[mod]["first_frame"][k] for k in
                                   ("cv_auc_mean", "cv_auc_pooled_oof", "test_auc")}, flush=True)
        print(mod, "pre-onset", {k: probes[mod]["pre_onset"][k] for k in
                                 ("cv_auc_mean", "cv_auc_pooled_oof", "test_auc", "n_train", "n_test")}, flush=True)
    out["probes"] = probes

    # ---------------------------------------------------------------- (2) scene clusters
    S = scene_desc(FE)
    G = S @ S.T
    np.fill_diagonal(G, -np.inf)
    nn_all = G.argmax(1)
    Gtt = S[te] @ S[tr].T
    nn_tr = tr[Gtt.argmax(1)]
    maxsim = Gtt.max(1)
    Z = scene_linkage(S)
    scenes = {"one_nn_agreement_all500": float(np.mean(y[nn_all] == y)),
              "test_to_train_1nn_agreement": float(np.mean(y[nn_tr] == y[te])),
              "test_max_sim_to_train": {
                  "median": float(np.median(maxsim)),
                  "frac_gt_0.9": float(np.mean(maxsim > 0.9)),
                  "frac_gt_0.95": float(np.mean(maxsim > 0.95)),
                  "n_disjoint_le_0.9": int(np.sum(maxsim <= DISJ_SIM)),
                  "n_disjoint_le_0.9_pos": int(np.sum((maxsim <= DISJ_SIM) & y[te])),
                  "n_disjoint_le_0.9_neg": int(np.sum((maxsim <= DISJ_SIM) & ~y[te])),
              }}
    cut_rows = {}
    for cut in CUTS:
        cl = clusters(Z, cut)
        labs = np.unique(cl)
        npos = np.array([y[cl == c].sum() for c in labs])
        nsz = np.array([(cl == c).sum() for c in labs])
        ge3 = nsz >= 3
        pure = (npos == 0) | (npos == nsz)
        trcl = set(cl[tr].tolist())
        cut_rows[str(cut)] = dict(
            n_clusters=int(len(labs)), n_singletons=int(np.sum(nsz == 1)),
            n_clusters_ge3=int(ge3.sum()), largest_cluster=int(nsz.max()),
            purity_overall=float(np.maximum(npos, nsz - npos).sum() / len(y)),
            n_pure_clusters=int(pure.sum()), n_mixed_clusters=int((~pure).sum()),
            pure_ge3=int((pure & ge3).sum()),
            pure_ge3_frac=float((pure & ge3).sum() / max(ge3.sum(), 1)),
            videos_in_pure_ge3=int(nsz[pure & ge3].sum()),
            test_videos_with_train_scene_cluster=float(np.mean([cl[i] in trcl for i in te])),
        )
    scenes["clusters_by_cut"] = cut_rows
    out["scenes"] = scenes
    print("scene main cut", cut_rows[str(MAIN_CUT)], flush=True)
    print("1nn all", scenes["one_nn_agreement_all500"], "test->train 1nn", scenes["test_to_train_1nn_agreement"],
          "disjoint", scenes["test_max_sim_to_train"], flush=True)

    # ---------------------------------------------------------------- (3) per-prompt zero-shot on train
    P = json.load(open(ROOT_PROMPTS, encoding="utf-8"))
    names = P["positive"] + P["negative"]
    kinds = ["positive"] * len(P["positive"]) + ["negative"] * len(P["negative"])
    T = ctx["T"]
    rows = []
    for j, nm in enumerate(names):
        mx = np.array([(FE["siglip"][i]["X"] @ T[j]).max() for i in tr])
        mn = np.array([(FE["siglip"][i]["X"] @ T[j]).mean() for i in tr])
        rows.append(dict(idx=j, prompt=nm, kind=kinds[j], text_norm=float(np.linalg.norm(T[j])),
                         auc_max_over_frames=float(L.auc(mx, y[tr])),
                         auc_mean_over_frames=float(L.auc(mn, y[tr]))))
    out["zero_shot_prompts_train"] = rows
    out["zero_shot_prompts_train_summary"] = dict(
        n_prompts=len(rows), n_below_0_5_max=int(sum(r["auc_max_over_frames"] < 0.5 for r in rows)),
        n_below_0_5_mean=int(sum(r["auc_mean_over_frames"] < 0.5 for r in rows)))
    dump(out, f"{RES}/c1_shortcut.json")
    print("wrote", f"{RES}/c1_shortcut.json", flush=True)


if __name__ == "__main__":
    main()
