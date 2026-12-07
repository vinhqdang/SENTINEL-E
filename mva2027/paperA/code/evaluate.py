"""Paper A protocol: CV selection on the 400 training videos, one-shot test scoring.

Definitions (see results/RESULTS.md for the write-up):
  alarm  = first sample time t (s) with largest persistent area >= a (one alarm per video).
  Timed (primary, design): TP if positive and alarm >= onset - 2 s. A positive with an
    alarm earlier than onset - 2 s is counted as FP (early alarm) and FN (event missed).
    A negative with any alarm is FP. Positive without alarm is FN.
  Untimed: predicted positive = any alarm.
  Contest-style (WACVW 2026 overview): TP if g - 5 <= p <= g + 10 (p = first alarm, g = onset);
    outside the window counts as FP and FN. Delay D = mean |p - g| over contest TPs;
    Dnorm = max(0, 1 - D / 10).
  F1 CIs: video bootstrap (2000 resamples). Precision, recall, accuracy: Clopper-Pearson 95%.
"""
import os
import sys
import json
import numpy as np
from scipy.stats import beta
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

META = "/home/user/SENTINEL-E/mva2027/common/mivia_meta.json"
SER = "/home/user/mva_cache/paperA/series"
RES = "/home/user/SENTINEL-E/mva2027/paperA/results"
TOL = 2.0
A_GRID = {"dino": [2, 4, 8, 16], "pix": [20, 40, 80, 160], "cls": [1]}
REP_DIR = {"dino": "dino", "pix": "pix", "cls": "cls"}
N_BOOT = 2000


def load_meta():
    vids = json.load(open(META))["videos"]
    m = dict(
        split=np.array([v["split"] for v in vids]),
        video=np.array([v["video"] for v in vids]),
        label=np.array([bool(v["label"]) for v in vids]),
        onset=np.array([float(v["onset_s"]) if v["label"] else np.nan for v in vids]),
        etype=np.array([v["event_type"] for v in vids]),
        tod=np.array([v["time_of_day"] for v in vids]),
    )
    return m


def load_rep(rep, meta):
    """Returns cfgs, alarm (nV, nC, nA), maxA (nV, nC), score (nV, nC) (AUC score)."""
    cdir = os.path.join(SER, REP_DIR[rep])
    cfgs = json.load(open(os.path.join(cdir, "configs.json")))
    ag = A_GRID[rep]
    nV, nC, nA = len(meta["video"]), len(cfgs), len(ag)
    alarm = np.full((nV, nC, nA), np.nan)
    maxA = np.zeros((nV, nC))
    score = np.zeros((nV, nC))
    for i, (sp, v) in enumerate(zip(meta["split"], meta["video"])):
        d = np.load(os.path.join(cdir, sp, v + ".npz"))
        t, area = d["t"], d["area"]
        assert area.shape == (nC, len(t)), (rep, v, area.shape)
        maxA[i] = area.max(axis=1)
        if rep == "cls":
            score[i] = d["win"].max(axis=1)
        else:
            score[i] = maxA[i]
        for k, a in enumerate(ag):
            hit = area >= a
            has = hit.any(axis=1)
            first = np.argmax(hit, axis=1)
            alarm[i, :, k] = np.where(has, t[first], np.nan)
    return cfgs, alarm, maxA, score


def counts(alarm, label, onset):
    has = ~np.isnan(alarm)
    timed_ok = label & has & (alarm >= onset - TOL)
    early = label & has & ~timed_ok
    tp = timed_ok.sum()
    fp = ((~label) & has).sum() + early.sum()
    fn = (label & ~timed_ok).sum()
    tn = ((~label) & ~has).sum()
    lo, hi = onset - 5.0, onset + 10.0
    in_win = label & has & (alarm >= lo) & (alarm <= hi)
    tpc = in_win.sum()
    fpc = ((~label) & has).sum() + (label & has & ~in_win).sum()
    fnc = (label & ~in_win).sum()
    u_tp = (label & has).sum()
    u_fp = ((~label) & has).sum()
    u_fn = (label & ~has).sum()
    return dict(tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn), early=int(early.sum()),
                tpc=int(tpc), fpc=int(fpc), fnc=int(fnc),
                utp=int(u_tp), ufp=int(u_fp), ufn=int(u_fn),
                n=int(len(label)), npos=int(label.sum()), nneg=int((~label).sum()))


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def cp_ci(k, n, alpha=0.05):
    if n == 0:
        return (np.nan, np.nan)
    lo = beta.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
    return float(lo), float(hi)


def timed_f1(alarm, label, onset):
    c = counts(alarm, label, onset)
    return prf(c["tp"], c["fp"], c["fn"])[2]


def boot_ci(fn, n, rng):
    vals = []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        v = fn(idx)
        if np.isfinite(v):
            vals.append(v)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (np.nan, np.nan)


def summarise(alarm, score, label, onset, seed=0):
    """Test/train summary for one (config, a) on a set of videos."""
    c = counts(alarm, label, onset)
    p, r, f = prf(c["tp"], c["fp"], c["fn"])
    n_alarm = c["tp"] + c["fp"]
    pu, ru, fu = prf(c["utp"], c["ufp"], c["ufn"])
    acc = (c["tp"] + c["tn"]) / c["n"]
    rng = np.random.default_rng(seed)
    has = ~np.isnan(alarm)

    def f1_boot(idx):
        return timed_f1(alarm[idx], label[idx], onset[idx])

    out = dict(counts=c, precision=p, recall=r, f1=f, accuracy=acc,
               untimed_precision=pu, untimed_recall=ru, untimed_f1=fu,
               precision_ci=cp_ci(c["tp"], n_alarm), recall_ci=cp_ci(c["tp"], c["npos"]),
               accuracy_ci=cp_ci(c["tp"] + c["tn"], c["n"]))
    if c["n"] >= 10 and c["npos"] and c["nneg"]:
        out["f1_ci"] = boot_ci(f1_boot, c["n"], rng)
        out["auc"] = float(roc_auc_score(label, score))
        out["auc_ci"] = boot_ci(lambda idx: roc_auc_score(label[idx], score[idx])
                                if label[idx].any() and (~label[idx]).any() else np.nan, c["n"], rng)
    # signed delay over timed TPs
    tmask = label & has & (alarm >= onset - TOL)
    d = alarm[tmask] - onset[tmask]
    if d.size:
        out["delay_signed_median"] = float(np.median(d))
        out["delay_signed_q25"] = float(np.percentile(d, 25))
        out["delay_signed_q75"] = float(np.percentile(d, 75))
        out["delay_signed_mean"] = float(np.mean(d))
    # contest-style
    pc, rc, fc = prf(c["tpc"], c["fpc"], c["fnc"])
    out["contest"] = dict(tp=c["tpc"], fp=c["fpc"], fn=c["fnc"], precision=pc, recall=rc, f1=fc,
                          precision_ci=cp_ci(c["tpc"], c["tpc"] + c["fpc"]),
                          recall_ci=cp_ci(c["tpc"], c["npos"]))
    inw = label & has & (alarm >= onset - 5.0) & (alarm <= onset + 10.0)
    if inw.any():
        D = float(np.mean(np.abs(alarm[inw] - onset[inw])))
        out["contest"]["D_abs_mean"] = D
        out["contest"]["Dnorm"] = max(0.0, 1.0 - D / 10.0)
    return out


def cv_select(rep, cfgs, alarm_tr, label_tr, onset_tr, etype_tr, rows_allowed=None):
    """5-fold stratified CV on training videos. Returns log entries sorted by CV mean F1."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    strat = np.where(label_tr, np.where(etype_tr == "static dumping", "static", "dynamic"), "neg")
    folds = list(skf.split(np.zeros(len(strat)), strat))
    nC, nA = alarm_tr.shape[1], alarm_tr.shape[2]
    log = []
    for c in range(nC):
        if rows_allowed is not None and c not in rows_allowed:
            continue
        for k in range(nA):
            if rep == "cls" and k > 0:
                continue
            al = alarm_tr[:, c, k]
            fold_f1 = []
            for _, te in folds:
                fold_f1.append(timed_f1(al[te], label_tr[te], onset_tr[te]))
            full = counts(al, label_tr, onset_tr)
            log.append(dict(rep=rep, cfg_index=c, cfg=cfgs[c], a=A_GRID[rep][k], a_index=k,
                            cv_f1_mean=float(np.mean(fold_f1)), cv_f1_sd=float(np.std(fold_f1)),
                            cv_f1_folds=[float(x) for x in fold_f1],
                            train_f1_timed=prf(full["tp"], full["fp"], full["fn"])[2],
                            train_f1_untimed=prf(full["utp"], full["ufp"], full["ufn"])[2]))
    log.sort(key=lambda e: -e["cv_f1_mean"])  # stable: grid order breaks ties
    return log


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", nargs="+", default=["dino", "pix", "cls"])
    ap.add_argument("--out", default=RES)
    args = ap.parse_args()
    res_dir = args.out
    os.makedirs(res_dir, exist_ok=True)
    meta = load_meta()
    tr = meta["split"] == "train"
    te = meta["split"] == "test"
    reps = args.reps
    loaded = {r: load_rep(r, meta) for r in reps}

    selection = {}
    full_log = {}
    for r in reps:
        cfgs, alarm, maxA, score = loaded[r]
        log = cv_select(r, cfgs, alarm[tr], meta["label"][tr], meta["onset"][tr], meta["etype"][tr])
        full_log[r] = log
        noP = [i for i, c in enumerate(cfgs) if c["P"] == 0.5]
        log_noP = cv_select(r, cfgs, alarm[tr], meta["label"][tr], meta["onset"][tr], meta["etype"][tr],
                            rows_allowed=set(noP))
        selection[r] = log[0]
        selection[r + "_noP"] = log_noP[0]
        full_log[r + "_noP"] = log_noP

    # frozen configs (chosen on training CV only)
    frozen = {}
    names = {"dino": "dino_persist", "pix": "pixel_persist", "cls": "cls_persist",
             "dino_noP": "dino_no_persistence", "cls_noP": "cls_no_persistence", "pix_noP": "pixel_no_persistence"}
    for key, e in selection.items():
        if key.replace("_noP", "") not in reps:
            continue
        frozen[names[key]] = dict(rep=e["rep"], cfg_index=e["cfg_index"], cfg=e["cfg"], a=e["a"],
                                  cv_f1_mean=e["cv_f1_mean"], cv_f1_sd=e["cv_f1_sd"])

    # one-shot test scoring with the frozen configs
    test_results = {}
    for name, fz in frozen.items():
        r = fz["rep"]
        cfgs, alarm, maxA, score = loaded[r]
        c, a_idx = fz["cfg_index"], A_GRID[r].index(fz["a"])
        al = alarm[te, c, a_idx]
        test_results[name] = dict(
            **{"config": fz["cfg"], "a": fz["a"], "cv_f1_mean": fz["cv_f1_mean"], "cv_f1_sd": fz["cv_f1_sd"]},
            overall=summarise(al, score[te, c], meta["label"][te], meta["onset"][te]),
        )
        # subgroups
        sub = {}
        lab, ons, et, tod = meta["label"][te], meta["onset"][te], meta["etype"][te], meta["tod"][te]
        groups = {
            "static": (~lab) | (et == "static dumping"),
            "dynamic": (~lab) | (et == "dynamic dumping"),
            "day": tod == "day",
            "night": tod == "night",
        }
        for gname, gm in groups.items():
            sub[gname] = summarise(al[gm], score[te, c][gm], lab[gm], ons[gm])
        test_results[name]["subgroups"] = sub
        # per-video predictions for audit
        test_results[name]["per_video"] = [
            dict(video=str(v), label=bool(l), onset=(None if np.isnan(o) else float(o)),
                 alarm=(None if np.isnan(x) else float(x)), max_area=int(m), score=float(s))
            for v, l, o, x, m, s in zip(meta["video"][te], lab, ons, al,
                                         maxA[te, c], score[te, c])
        ]

    # training-set AUC of the frozen configs (info only, not used for selection)
    for name, fz in frozen.items():
        r = fz["rep"]
        cfgs, alarm, maxA, score = loaded[r]
        test_results[name]["train_auc_info"] = float(roc_auc_score(meta["label"][tr], score[tr, fz["cfg_index"]]))

    json.dump(dict(protocol=dict(tolerance_s=TOL, contest_window_s=[-5, 10], folds=5,
                                 selection="max mean held-out 5-fold timed F1 on 400 training videos",
                                 n_train=int(tr.sum()), n_test=int(te.sum()), n_boot=N_BOOT),
                   frozen_configs=frozen),
              open(os.path.join(res_dir, "chosen_config.json"), "w"), indent=1)
    json.dump({k: v[:300] for k, v in full_log.items()}, open(os.path.join(res_dir, "cv_selection_log.json"), "w"),
              indent=1)
    json.dump(test_results, open(os.path.join(res_dir, "test_results.json"), "w"), indent=1, default=float)
    print("frozen:")
    for k, fz in frozen.items():
        tr_ = test_results[k]["overall"]
        print(f"{k:24s} cfg={fz['cfg']} a={fz['a']} cvF1={fz['cv_f1_mean']:.3f}+-{fz['cv_f1_sd']:.3f} "
              f"TEST F1={tr_['f1']:.3f} P={tr_['precision']:.3f} R={tr_['recall']:.3f} "
              f"AUC={tr_.get('auc', float('nan')):.3f} untimedF1={tr_['untimed_f1']:.3f}")


if __name__ == "__main__":
    main()
