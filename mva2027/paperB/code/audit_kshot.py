#!/usr/bin/env python3
"""k-shot runs of the audit probes on the SAME draws as the main study (train-only selection).

variant "ff"    = first-frame probe: logistic on frame-0 embedding only (video score = frame-0 score);
                  also applied to every test frame (all-frame scores, used for C2 a/b).
variant "delta" = de-biased delta probe: [x_t - mean(x, t<2 s), ctx_t - mean(ctx, t<2 s)].
Selection (C, pooling n, threshold) is identical to s02_run.oof_selection (inner stratified CV on the
k-shot train subset). Test is scored once with the frozen choices.
Cache: mva_cache/paperB/audit/kshot_{variant}_{mod}_k{k}.pkl
Run: python3 -I audit_kshot.py [--variants ff delta] [--mods siglip dino] [--ks ...]
"""
import sys, os, pickle, argparse, time
sys.path.insert(0, "/home/user/SENTINEL-E/mva2027/paperB/code")
from audit_common import *  # noqa


def run_one(variant, mod, k, V, FE, y, onset, tr, te, ctx):
    FEv = ff_fe(FE[mod]) if variant == "ff" else delta_fe(FE[mod])
    recs = []
    for d in range(N_DRAWS):
        S = S2.draw_ids(V, k, d)
        seed = 100000 * k + d
        best, _ = S2.oof_selection("lp_siglip", FEv, V, S, ctx, seed)
        C = best["h"]
        n = 1 if variant == "ff" else best["n"]
        theta = best["theta"]
        res = S2.run_method("lp_siglip", FEv, S, list(te), [C], ctx, V)
        scores = res[C]
        times = [FEv[i]["t"] for i in te]
        Bstd = L.Bundle(scores, times, list(y[te]), list(onset[te]), n)
        m = L.metrics_at(Bstd, theta)
        rec = dict(draw=d, k=k, variant=variant, mod=mod, C=float(C), n=int(n), theta=float(theta),
                   oof_F1=float(best["F1"]), oof_AUC_v=float(best["AUC_v"]),
                   AUC_v=m["AUC_v"], F1=m["F1"], FPR=m["FPR"], TP=m["TP"], FP=m["FP"],
                   bundle=Bstd, bundle_all=None)
        if variant == "ff":
            # same probe applied to every test frame (refit with identical C on identical rows)
            X, yy, w = L.frame_targets(V, FEv, S)
            th, b = L.fit_lp(X, yy, w, C)
            allraw = [FE[mod][i]["X"] @ th + b for i in te]
            rec["sanity_frame0_maxdiff"] = float(max(abs(scores[j][0] - allraw[j][0])
                                                     for j in range(len(te))))
            rec["bundle_all"] = L.Bundle(allraw, [FE[mod][i]["t"] for i in te],
                                         list(y[te]), list(onset[te]), 1)
        else:
            rec["bundle_all"] = Bstd
        recs.append(rec)
        print(f"{variant} {mod} k={k} d={d} C={C} n={n} th={theta:.3f} "
              f"AUCv={m['AUC_v']:.3f} F1={m['F1']:.3f}", flush=True)
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="*", default=["ff", "delta"])
    ap.add_argument("--mods", nargs="*", default=MODS)
    ap.add_argument("--ks", nargs="*", type=int, default=K)
    a = ap.parse_args()
    t0 = time.time()
    V, FE, y, onset, tr, te = env()
    ctx = text_ctx()
    for variant in a.variants:
        for mod in a.mods:
            for k in a.ks:
                path = f"{AUD}/kshot_{variant}_{mod}_k{k}.pkl"
                if os.path.exists(path):
                    print("skip", path, flush=True)
                    continue
                recs = run_one(variant, mod, k, V, FE, y, onset, tr, te, ctx)
                pickle.dump(recs, open(path + ".tmp", "wb"))
                os.replace(path + ".tmp", path)
                print(f"saved {path} t={time.time()-t0:.0f}s", flush=True)
    print("DONE kshot", flush=True)


if __name__ == "__main__":
    main()
