#!/usr/bin/env python3
"""Paper B experiment driver.

Arms: zero-shot SigLIP (train-calibrated and zero-label), few-shot linear probes (SigLIP, DINOv2 CLS,
optionally R(2+1)D), CLAP-style text-initialised probe, Tip-Adapter-F-lite cache, WiSE-FT-style
interpolation. Every (method, k, draw) is selected on the k-shot training videos only (inner CV),
then scored once on the 100 test videos. Results are cached per (method, k) under mva_cache/paperB.
Run with: python3 -I s02_run.py [--methods ...] [--no-r2p1d]
"""
import sys, os, pickle, argparse, time, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import lib as L

FEAT_LOG = "/home/user/runlogs/mva_r2p1d.log"
t0 = time.time()


def log(msg):
    print(f"[{time.time()-t0:7.1f}s] {msg}", flush=True)


def stratified_folds(pos, neg, K, seed):
    rng = np.random.default_rng(seed)
    pos = rng.permutation(pos); neg = rng.permutation(neg)
    pf = np.array_split(pos, K); nf = np.array_split(neg, K)
    return [np.concatenate([pf[f], nf[f]]) for f in range(K)]


def hyper_grid(method):
    if method in ("lp_siglip", "lp_dino", "lp_r2p1d", "clap_siglip"):
        return list(L.C_GRID)
    if method == "wise_siglip":
        return [(C, a) for C in L.C_GRID for a in (0.25, 0.5, 0.75, 1.0)]
    if method == "tip_siglip":
        return [(a, b) for a in (1.0, 2.0, 4.0, 8.0) for b in (1.0, 5.0, 20.0)]
    raise ValueError(method)


def run_method(method, FEm, train_ids, eval_ids, hypers, ctx, vids):
    """Fit on train_ids for each hyper value; return {h: [frame scores per eval video]}."""
    out = {}
    zs = ctx["zs_head"]
    D0 = zs.shape[0]  # raw SigLIP dim (768); probes use [X, ctx] concatenation
    if method in ("lp_siglip", "lp_dino", "lp_r2p1d", "clap_siglip"):
        X, y, w = L.frame_targets(vids, FEm, train_ids)
        D = X.shape[1]
        w0 = None
        if method == "clap_siglip":
            w0 = np.concatenate([zs, np.zeros(D - D0)])
        for C in hypers:
            th, b = L.fit_lp(X, y, w, C, w0)
            out[C] = [FEm[i]["_F"] @ th + b for i in eval_ids]
        return out
    if method == "wise_siglip":
        X, y, w = L.frame_targets(vids, FEm, train_ids)
        D = X.shape[1]
        zfull = np.concatenate([zs, np.zeros(D - D0)])
        cache = {}
        for (C, a) in hypers:
            if C not in cache:
                cache[C] = L.fit_lp(X, y, w, C, None)
            th, b = cache[C]
            wv = (1 - a) * zfull + a * th
            out[(C, a)] = [FEm[i]["_F"] @ wv + a * b for i in eval_ids]
        return out
    if method == "tip_siglip":
        X, y, w = L.frame_targets(vids, FEm, train_ids)
        K = X[:, :D0].astype(np.float32)
        s = (2 * y - 1).astype(np.float32)
        wf = w.astype(np.float32)
        Xe_list = [FEm[i]["X"] for i in eval_ids]
        lens = [len(x) for x in Xe_list]
        Xe = np.vstack(Xe_list)
        zs_e = Xe @ zs.astype(np.float32)
        for beta in sorted({b for _, b in hypers}):
            A = np.exp(-beta * (1.0 - Xe @ K.T))
            c = (A @ (wf * s)) / (A @ wf)
            cs = np.split(c, np.cumsum(lens)[:-1])
            zsl = np.split(zs_e, np.cumsum(lens)[:-1])
            for (a, bb) in hypers:
                if bb == beta:
                    out[(a, bb)] = [zsl[j] + a * cs[j] for j in range(len(eval_ids))]
            del A
        return out
    raise ValueError(method)


def oof_selection(method, FEm, vids, S, ctx, seed):
    """Inner stratified CV on the k-shot subset S. Select (hyper, pooling n, threshold) by OOF video F1."""
    lab = {i: vids[i]["label"] for i in S}
    pos = [i for i in S if lab[i]]; neg = [i for i in S if not lab[i]]
    K = min(5, len(pos))
    folds = stratified_folds(np.array(pos), np.array(neg), K, seed)
    hypers = hyper_grid(method)
    oof = {h: {} for h in hypers}
    for f in folds:
        ev = list(f)
        tr = [i for i in S if i not in set(ev)]
        res = run_method(method, FEm, tr, ev, hypers, ctx, vids)
        for h in hypers:
            for j, i in enumerate(ev):
                oof[h][i] = res[h][j]
    Sl = list(S)
    times = [FEm[i]["t"] for i in Sl]
    labs = [vids[i]["label"] for i in Sl]
    ons = [vids[i]["onset"] for i in Sl]
    table = []
    for h in hypers:
        for n in L.NGRID:
            B = L.Bundle([oof[h][i] for i in Sl], times, labs, ons, n)
            th, f1 = L.pick_theta(B)
            m = L.metrics_at(B, th)
            table.append(dict(h=h, n=n, theta=th, F1=m["F1"], AUC_v=m["AUC_v"], FPR=m["FPR"]))
    best = max(table, key=lambda r: (round(r["F1"], 10), r["AUC_v"] if np.isfinite(r["AUC_v"]) else -1))
    return best, table


def draw_ids(vids, k, draw):
    tr_pos = [i for i, v in enumerate(vids) if v["split"] == "train" and v["label"]]
    tr_neg = [i for i, v in enumerate(vids) if v["split"] == "train" and not v["label"]]
    rng = np.random.default_rng(10000 * k + draw)
    p = rng.choice(tr_pos, size=k, replace=False)
    n = rng.choice(tr_neg, size=k, replace=False)
    return sorted(int(x) for x in np.concatenate([p, n]))


def subgroup_masks(vids, test_ids):
    typ = np.array([vids[i]["typ"] for i in test_ids])
    tod = np.array([vids[i]["tod"] for i in test_ids])
    lab = np.array([vids[i]["label"] for i in test_ids])
    return {
        "static": (typ == "static") | (typ == "normal"),
        "dynamic": (typ == "dynamic") | (typ == "normal"),
        "day": tod == "day",
        "night": tod == "night",
    }


def eval_test(B, theta, vids, test_ids):
    m = L.metrics_at(B, theta)
    opt_th, opt_f1 = L.pick_theta(B)
    m["opt_theta"] = opt_th; m["opt_F1"] = opt_f1; m["F1_gap_opt_minus_train"] = opt_f1 - m["F1"]
    sub = {}
    for name, mask in subgroup_masks(vids, test_ids).items():
        idx = np.where(mask)[0]
        Bs = B.sub(idx)
        sub[name] = L.metrics_at(Bs, theta)
        sub[name]["n_pos"] = int(Bs.lab.sum()); sub[name]["n_neg"] = int((~Bs.lab).sum())
    m["subgroups"] = sub
    return m


def r2p1d_ready(vids):
    """R(2+1)D arm is used only when the extraction log reports DONE after its latest start
    and every video has a feature file."""
    if not os.path.exists(FEAT_LOG):
        return False
    lines = open(FEAT_LOG, encoding="utf-8", errors="replace").read().splitlines()
    starts = [i for i, l in enumerate(lines) if "r2p1d start" in l]
    if not starts or not any("r2p1d DONE" in l for l in lines[starts[-1]:]):
        return False
    return all(os.path.exists(f"{L.FEAT}/r2p1d/{v['split']}/{v['name']}.npz") for v in vids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--no-r2p1d", action="store_true")
    ap.add_argument("--ks", nargs="*", type=int, default=L.K_SHOT)
    ap.add_argument("--draws", type=int, default=L.N_DRAWS)
    args = ap.parse_args()

    vids = L.load_videos()
    train_ids = [i for i, v in enumerate(vids) if v["split"] == "train"]
    test_ids = [i for i, v in enumerate(vids) if v["split"] == "test"]
    tz = np.load(f"{L.CACHE}/text_emb.npz")
    T = tz["emb"].astype(np.float32); ls = float(tz["logit_scale"])
    npos = int(tz["n_pos"])
    zs_head = (ls * (T[:npos].mean(0) - T[npos:].mean(0))).astype(np.float32)
    ctx = dict(zs_head=zs_head, T=T, ls=ls, npos=npos)

    have_r2p1d = r2p1d_ready(vids) and not args.no_r2p1d
    mods = ["siglip", "dino"] + (["r2p1d"] if have_r2p1d else [])
    log(f"features: {mods}; r2p1d included={have_r2p1d}")
    FE = {m: L.load_feats(m, vids) for m in mods}
    log("features loaded")

    # ---------------- zero-shot SigLIP (calibration on all 400 train videos; zero-label variant)
    zs_path = f"{L.CACHE}/zs_record.pkl"
    if not os.path.exists(zs_path):
        def zs_bundle(ids, n):
            sc = [FE["siglip"][i]["X"] @ zs_head for i in ids]
            return L.Bundle(sc, [FE["siglip"][i]["t"] for i in ids],
                            [vids[i]["label"] for i in ids], [vids[i]["onset"] for i in ids], n)
        rows = []
        for n in L.NGRID:
            B = zs_bundle(train_ids, n)
            th, f1 = L.pick_theta(B)
            m = L.metrics_at(B, th)
            rows.append(dict(n=n, theta=th, F1=m["F1"], AUC_v=m["AUC_v"]))
        best = max(rows, key=lambda r: (round(r["F1"], 10), r["AUC_v"]))
        Bt = zs_bundle(test_ids, best["n"])
        zs_cal = eval_test(Bt, best["theta"], vids, test_ids)
        zs_cal.update(n=best["n"], theta=best["theta"], train_grid=rows, train_F1=best["F1"],
                      train_AUC_v=best["AUC_v"],
                      train_FPR=L.metrics_at(zs_bundle(train_ids, best["n"]), best["theta"])["FPR"])
        # zero-label variant: no pooling, threshold at the prompt-probability midpoint (logit diff 0)
        B0 = zs_bundle(test_ids, 1)
        zs0 = eval_test(B0, 0.0, vids, test_ids)
        zs0.update(n=1, theta=0.0)
        pickle.dump(dict(zs_cal=zs_cal, zs0=zs0, bundle_cal=Bt, bundle_zs0=B0), open(zs_path, "wb"))
        log(f"zero-shot: n={best['n']} theta={best['theta']:.4f} testF1={zs_cal['F1']:.3f} AUCv={zs_cal['AUC_v']:.3f}")

    methods = args.methods or (["lp_siglip", "lp_dino", "clap_siglip", "tip_siglip", "wise_siglip"]
                               + (["lp_r2p1d"] if have_r2p1d else []))
    for method in methods:
        mod = {"lp_siglip": "siglip", "clap_siglip": "siglip", "tip_siglip": "siglip",
               "wise_siglip": "siglip", "lp_dino": "dino", "lp_r2p1d": "r2p1d"}[method]
        for k in args.ks:
            cpath = f"{L.CACHE}/draws_{method}_k{k}.pkl"
            if os.path.exists(cpath):
                log(f"skip cached {method} k={k}")
                continue
            recs = []
            for d in range(args.draws):
                S = draw_ids(vids, k, d)
                seed = 100000 * k + d
                best, table = oof_selection(method, FE[mod], vids, S, ctx, seed)
                hypers_final = [best["h"]]
                res = run_method(method, FE[mod], S, test_ids, hypers_final, ctx, vids)
                scores = res[best["h"]]
                Bt = L.Bundle(scores, [FE[mod][i]["t"] for i in test_ids],
                              [vids[i]["label"] for i in test_ids],
                              [vids[i]["onset"] for i in test_ids], best["n"])
                m = eval_test(Bt, best["theta"], vids, test_ids)
                m.update(draw=d, k=k, method=method, hyper=str(best["h"]), n=best["n"],
                         theta=best["theta"], oof_F1=best["F1"], oof_AUC_v=best["AUC_v"],
                         oof_FPR=best["FPR"], train_ids=[vids[i]["name"] for i in S],
                         bundle=Bt, oof_table=table)
                recs.append(m)
                log(f"{method} k={k} draw={d} h={best['h']} n={best['n']} th={best['theta']:.3f} "
                    f"oofF1={best['F1']:.3f} testF1={m['F1']:.3f} AUCv={m['AUC_v']:.3f}")
            pickle.dump(recs, open(cpath + ".tmp", "wb")); os.replace(cpath + ".tmp", cpath)
    log("DONE run")


if __name__ == "__main__":
    main()
