#!/usr/bin/env python3
"""C2 event-sensitive metrics and C3 de-biased probes under the same metrics.

Arms (per k and draw, test scored with frozen train-selected choices; cached draws are reused, no refit):
  zs_cal, zs_zero_label (zero-shot SigLIP), lp_siglip, lp_dino, clap_siglip, tip_siglip, wise_siglip (main study),
  ff_siglip, ff_dino (first-frame probe), delta_siglip, delta_dino (de-biased delta probe; C3).
Metrics:
  (a) within-video onset AUC on test positives with onset >= 4 s: frames t>=onset vs t<onset-2 s, pooled score.
      Per video: mean over draws; mean over videos and bootstrap CI over videos.
  (b) baseline-referenced video AUC: score = max_t s(t) - mean(s(t) for t<2 s).
  (c) scene-disjoint test subset (no train video with scene similarity > 0.9): n pos/neg, video AUC, F1 at frozen theta.
  (d) scene-grouped 5-fold CV over all 500 videos (GroupKFold on scene clusters, cut 0.10), k=all training-fold
      videos; C and pooling n chosen by inner GroupKFold(4) on the training folds (video AUC); video AUC on the
      held-out fold. Applies to LP-SigLIP, LP-DINO, first-frame and delta probes.
Output: results/audit/c2_arms.json, results/audit/c2_groupcv.json
"""
import sys, pickle, os
sys.path.insert(0, "/home/user/SENTINEL-E/mva2027/paperB/code")
from audit_common import *  # noqa

ARMS_MAIN = ["lp_siglip", "lp_dino", "clap_siglip", "tip_siglip", "wise_siglip"]


def load_arms():
    arms = {}
    zr = pickle.load(open(f"{L.CACHE}/zs_record.pkl", "rb"))
    arms["zs_cal"] = {"zero-shot": [dict(Bstd=zr["bundle_cal"], theta=float(zr["zs_cal"]["theta"]))]}
    arms["zs_zero_label"] = {"zero-shot": [dict(Bstd=zr["bundle_zs0"], theta=0.0)]}
    for m in ARMS_MAIN:
        arms[m] = {}
        for k in K:
            recs = pickle.load(open(f"{L.CACHE}/draws_{m}_k{k}.pkl", "rb"))
            arms[m][k] = [dict(Bstd=r["bundle"], theta=float(r["theta"])) for r in recs]
    for variant in ["ff", "delta"]:
        for mod in MODS:
            name = f"{variant}_{mod}"
            arms[name] = {}
            for k in K:
                recs = pickle.load(open(f"{AUD}/kshot_{variant}_{mod}_k{k}.pkl", "rb"))
                arms[name][k] = [dict(Bstd=r["bundle"], Ball=r["bundle_all"], theta=float(r["theta"]))
                                 for r in recs]
    return arms


def evaluate(item, elig, disj):
    Bs = item["Bstd"]
    Ba = item["Ball"] if item.get("Ball") is not None else Bs
    th = item["theta"]
    m = L.metrics_at(Bs, th)
    on = onset_aucs(Ba, elig)
    bv = base_video_scores(Ba)
    md = L.metrics_at(Bs.sub(disj), th)
    return dict(AUC_v=m["AUC_v"], F1=m["F1"], onset=on,
                onset_mean=float(np.nanmean(on)) if np.isfinite(on).any() else float("nan"),
                base_auc=float(L.auc(bv, Ba.lab)),
                disj_AUC_v=md["AUC_v"], disj_F1=md["F1"],
                disj_npos=int(Bs.sub(disj).lab.sum()), disj_nneg=int((~Bs.sub(disj).lab).sum()))


def summarise(rows):
    def ms(key):
        x = np.array([r[key] for r in rows], float)
        return dict(mean=float(np.nanmean(x)), sd=float(np.nanstd(x, ddof=1)) if len(x) > 1 else 0.0,
                    per_draw=[float(v) for v in x])
    M = np.array([r["onset"] for r in rows], float)           # draws x eligible videos
    per_video = np.nanmean(M, axis=0)
    out = dict(AUC_v=ms("AUC_v"), F1=ms("F1"), onset_mean_per_draw=ms("onset_mean"),
               base_auc=ms("base_auc"), disj_AUC_v=ms("disj_AUC_v"), disj_F1=ms("disj_F1"),
               n_draws=len(rows), disj_npos=rows[0]["disj_npos"], disj_nneg=rows[0]["disj_nneg"])
    out["onset_video_boot"] = boot_ci(per_video, seed=0)
    return out


def grouped_cv(V, FE, y, groups):
    ids = np.arange(len(V))
    res = {}
    for variant in ["lp", "ff", "delta"]:
        for mod in MODS:
            F = FE[mod]
            FEv = F if variant == "lp" else (ff_fe(F) if variant == "ff" else delta_fe(F))
            nlist = [1] if variant == "ff" else list(L.NGRID)
            fold_auc, chosen, pooled_s, pooled_y = [], [], [], []
            for tr_i, te_i in GroupKFold(5).split(ids, groups=groups):
                inner = {}
                for C in GRID_C:
                    for ia, ib in GroupKFold(4).split(tr_i, groups=groups[tr_i]):
                        a, b = tr_i[ia], tr_i[ib]
                        X, yy, w = L.frame_targets(V, FEv, list(a))
                        th, bb = L.fit_lp(X, yy, w, C)
                        for n in nlist:
                            s = np.array([L.causal_mean(FEv[i]["_F"] @ th + bb, n).max() for i in b])
                            inner.setdefault((C, n), []).append(L.auc(s, y[b]))
                (C, n) = max(inner, key=lambda key: np.nanmean(inner[key]))
                X, yy, w = L.frame_targets(V, FEv, list(tr_i))
                th, bb = L.fit_lp(X, yy, w, C)
                s = np.array([L.causal_mean(FEv[i]["_F"] @ th + bb, n).max() for i in te_i])
                fold_auc.append(float(L.auc(s, y[te_i])))
                chosen.append(dict(C=float(C), n=int(n), inner_auc=float(np.nanmean(inner[(C, n)]))))
                pooled_s.append(s); pooled_y.append(y[te_i])
            name = f"{variant}_{mod}"
            res[name] = dict(fold_auc=fold_auc, mean=float(np.mean(fold_auc)),
                             sd=float(np.std(fold_auc, ddof=1)),
                             pooled_auc=float(L.auc(np.concatenate(pooled_s), np.concatenate(pooled_y))),
                             chosen=chosen)
            print("groupcv", name, round(res[name]["mean"], 3), round(res[name]["sd"], 3), flush=True)
    return res


def main():
    V, FE, y, onset, tr, te = env()
    S = scene_desc(FE)
    Z = scene_linkage(S)
    elig = onset_eligible(te, y, onset)
    disj = disjoint_positions(S, tr, te)
    arms = load_arms()
    out = dict(
        definitions=dict(
            elig="test positives with onset >= 4 s (n given in n_elig)",
            disjoint=f"test videos with max cosine similarity to any train scene descriptor <= {DISJ_SIM}",
            onset_auc="AUC over frames: positives t>=onset, negatives t<onset-2 s, pooled score; "
                      "onset_video_boot = bootstrap over videos (2000 resamples, 2.5/97.5 pct) of the "
                      "per-video AUC averaged over draws",
            base_auc="AUC of max_t s(t) - mean(s(t): t<2 s) over all test videos",
            disj_F1="protocol video F1 at the frozen train-selected threshold on the disjoint subset",
            cached_arms="lp/clap/tip/wise/zs use the cached draw records (no refit)",
            ff="first-frame probe: video score = frame-0 score; onset/base use the same probe applied to all frames "
               "with pooling n=1",
            delta="de-biased delta probe, same selection as main study (s02_run.oof_selection)",
        ),
        n_elig=int(len(elig)), n_test=int(len(te)), n_disjoint=int(len(disj)),
        n_disjoint_pos=int(y[te][disj].sum()), n_disjoint_neg=int((~y[te][disj]).sum()),
    )
    arms_out = {}
    for name, bk in arms.items():
        arms_out[name] = {}
        for k, items in bk.items():
            rows = [evaluate(it, elig, disj) for it in items]
            arms_out[name][str(k)] = summarise(rows)
            print(name, k, "AUCv %.3f F1 %.3f onset %.3f base %.3f disjAUC %s" % (
                arms_out[name][str(k)]["AUC_v"]["mean"], arms_out[name][str(k)]["F1"]["mean"],
                arms_out[name][str(k)]["onset_mean_per_draw"]["mean"],
                arms_out[name][str(k)]["base_auc"]["mean"],
                arms_out[name][str(k)]["disj_AUC_v"]["mean"]), flush=True)
    out["arms"] = arms_out
    dump(out, f"{RES}/c2_arms.json")
    print("wrote c2_arms.json", flush=True)

    groups = clusters(Z, MAIN_CUT)
    gcv = grouped_cv(V, FE, y, groups)
    dump(dict(definition=("GroupKFold(5) over all 500 videos, groups = scene clusters at cut 0.10; "
                          "inner GroupKFold(4) on training folds selects (C, pooling n) by mean video AUC; "
                          "video score = max over causally pooled frame scores (n=1 for first-frame); "
                          "reported: mean and sd of the 5 held-out fold AUCs"),
              n_groups=int(len(np.unique(groups))), results=gcv),
         f"{RES}/c2_groupcv.json")
    print("wrote c2_groupcv.json", flush=True)


if __name__ == "__main__":
    main()
