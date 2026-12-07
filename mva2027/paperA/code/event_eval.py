#!/usr/bin/env python3
"""Paper A event-sensitive evaluation with the frozen configs (no re-tuning, test split only).

Run: python3 -I /home/user/SENTINEL-E/mva2027/paperA/code/event_eval.py

Inputs: results/chosen_config.json (frozen by evaluate.py on training CV), cached per-video series
(/home/user/mva_cache/paperA/series), scene and eligibility helpers from the Paper B audit code,
and the audit's comparison arms (paperB/results/audit/c2_arms.json).

Per-frame score (the series the video AUC is computed from):
  DINOv2 and pixel: persistent area(t) (cells or blocks).
  CLS: window-minimum persistent novelty (the cached 'win' series), as in evaluate.py.
Alarm: first t with area(t) >= a (evaluate.py convention).

Metrics (AUDIT.md definitions):
  (a) within-video onset AUC on test positives with onset >= 4 s: frames t >= onset vs t < onset - 2 s;
      mean over eligible videos, bootstrap CI over videos (audit_common.boot_ci, 2000 resamples).
  (b) baseline-referenced video AUC: max_t s(t) - mean(s(t): t < 2 s), all test videos.
  (c) scene-disjoint subset (max DINO scene similarity to train <= 0.9): video AUC and timed F1.
  (d) timed F1 and contest-window metrics (evaluate.summarise).
Writes results/event_metrics.json and a generated section in results/RESULTS.md (replaced on rerun).
"""
import os
import sys
import json

PA_CODE = "/home/user/SENTINEL-E/mva2027/paperA/code"
PB_CODE = "/home/user/SENTINEL-E/mva2027/paperB/code"
PA_RES = "/home/user/SENTINEL-E/mva2027/paperA/results"
PB_AUDIT = "/home/user/SENTINEL-E/mva2027/paperB/results/audit"
for _p in (PA_CODE, PB_CODE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import evaluate as E  # noqa: E402
import audit_common as AC  # noqa: E402
import lib as L  # noqa: E402

MARK_START = "<!-- event-section:start -->"
MARK_END = "<!-- event-section:end -->"

METHODS = [
    ("DINOv2 patch persistence", "dino_persist", True),
    ("Pixel MOG2 persistence", "pixel_persist", True),
    ("CLS persistence", "cls_persist", True),
    ("DINOv2, no persistence", "dino_no_persistence", False),
    ("Pixel, no persistence", "pixel_no_persistence", False),
    ("CLS, no persistence", "cls_no_persistence", False),
]


def load_test_series(rep, c, meta, te_idx):
    """Per-frame alarm series (area), score series and times for the frozen config c, test videos only."""
    cdir = os.path.join(E.SER, E.REP_DIR[rep])
    times, area, score = [], [], []
    for i in te_idx:
        sp, v = meta["split"][i], meta["video"][i]
        d = np.load(os.path.join(cdir, sp, v + ".npz"))
        t = d["t"].astype(float)
        a = d["area"][c].astype(float)
        s = d["win"][c].astype(float) if rep == "cls" else a
        times.append(t)
        area.append(a)
        score.append(s)
    return times, area, score


def onset_aucs(times, score, lab, ons, elig):
    """Audit onset AUC per eligible positive: frames t >= onset vs t < onset - 2 s, per-frame score."""
    out = []
    for j in elig:
        t, s, on = times[j], score[j], ons[j]
        pos = t >= on
        neg = t < on - L.ONSET_TOL
        m = pos | neg
        out.append(L.auc(s[m], pos[m]) if (pos.any() and neg.any()) else np.nan)
    return np.array(out, float)


def base_scores(times, score):
    """Audit baseline-referenced score: max_t s(t) - mean(s(t): t < 2 s)."""
    return np.array([s.max() - s[t < AC.BASE_SEC].mean() for t, s in zip(times, score)], float)


def evaluate_method(rep, c, a, meta, te_idx, disj, elig):
    lab = meta["label"][te_idx]
    ons = meta["onset"][te_idx]
    times, area, score = load_test_series(rep, c, meta, te_idx)
    alarm = np.array([t[np.argmax(ar >= a)] if (ar >= a).any() else np.nan
                      for t, ar in zip(times, area)], float)
    smax = np.array([s.max() for s in score], float)

    overall = E.summarise(alarm, smax, lab, ons)
    dis = E.summarise(alarm[disj], smax[disj], lab[disj], ons[disj])
    on = onset_aucs(times, score, lab, ons, elig)
    bs = base_scores(times, score)
    return dict(
        overall=overall,
        onset=dict(mean=float(np.nanmean(on)), per_video=[float(x) for x in on],
                   ci=AC.boot_ci(on, seed=0), n=int(np.isfinite(on).sum())),
        base_auc=float(L.auc(bs, lab)),
        disjoint=dis,
        n_disjoint_pos=int(lab[disj].sum()), n_disjoint_neg=int((~lab[disj]).sum()),
    )


def compact(r):
    o, c = r["overall"], r["overall"]["contest"]
    return dict(
        video_auc=o["auc"], video_auc_ci=o["auc_ci"],
        timed_precision=o["precision"], timed_recall=o["recall"],
        timed_f1=o["f1"], timed_f1_ci=o["f1_ci"], accuracy=o["accuracy"],
        untimed_f1=o["untimed_f1"], counts=o["counts"],
        delay_signed_median=o.get("delay_signed_median"),
        contest_f1=c["f1"], contest_dnorm=c.get("Dnorm"),
        onset_auc_mean=r["onset"]["mean"], onset_auc_ci=(r["onset"]["ci"]["lo"], r["onset"]["ci"]["hi"]),
        onset_n=r["onset"]["ci"]["n"],
        base_ref_video_auc=r["base_auc"],
        disjoint_video_auc=r["disjoint"]["auc"], disjoint_video_auc_ci=r["disjoint"]["auc_ci"],
        disjoint_timed_f1=r["disjoint"]["f1"], disjoint_timed_f1_ci=r["disjoint"]["f1_ci"],
        disjoint_counts=r["disjoint"]["counts"],
        n_disjoint_pos=r["n_disjoint_pos"], n_disjoint_neg=r["n_disjoint_neg"],
    )


def fmt(x, ci=None):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    s = f"{x:.3f}"
    if ci is not None:
        s += f" [{ci[0]:.2f}, {ci[1]:.2f}]"
    return s


def main():
    meta = E.load_meta()
    te_idx = np.where(meta["split"] == "test")[0]
    # the audit's own environment, scene descriptor and subset definitions
    V, FE, y, onset, tr, te = AC.env()
    assert [v["name"] for v in V] == list(meta["video"]), "video order differs from the paper A meta"
    assert np.array_equal(te, te_idx), "test index order differs"
    S = AC.scene_desc(FE)
    disj = AC.disjoint_positions(S, tr, te)       # positions within the test list
    elig = AC.onset_eligible(te, y, onset)        # positions within the test list
    assert len(disj) == 69 and int(y[te][disj].sum()) == 40, (len(disj), int(y[te][disj].sum()))
    assert len(elig) == 38, len(elig)

    frozen = json.load(open(os.path.join(PA_RES, "chosen_config.json")))["frozen_configs"]
    tr_res = json.load(open(os.path.join(PA_RES, "test_results.json")))

    out_methods = {}
    for label, key, _ in METHODS:
        fz = frozen[key]
        rep, c = fz["rep"], fz["cfg_index"]
        # the frozen config row must match the cached grid row
        cfgs = json.load(open(os.path.join(E.SER, E.REP_DIR[rep], "configs.json")))
        assert cfgs[c] == fz["cfg"], (key, cfgs[c], fz["cfg"])
        r = evaluate_method(rep, c, fz["a"], meta, te_idx, disj, elig)
        ref = tr_res[key]["overall"]
        assert abs(ref["f1"] - r["overall"]["f1"]) < 1e-9, (key, ref["f1"], r["overall"]["f1"])
        assert abs(ref["auc"] - r["overall"]["auc"]) < 1e-9, (key, ref["auc"], r["overall"]["auc"])
        out_methods[key] = dict(label=label, rep=rep, config=fz["cfg"], a=fz["a"],
                                score_series=("win (persistent novelty)" if rep == "cls" else "area"),
                                **compact(r))
        print(f"{key:22s} AUC {r['overall']['auc']:.3f} onset {r['onset']['mean']:.3f} "
              f"base {r['base_auc']:.3f} disjAUC {r['disjoint']['auc']:.3f} "
              f"timedF1 {r['overall']['f1']:.3f} disjF1 {r['disjoint']['f1']:.3f}", flush=True)

    arms = json.load(open(os.path.join(PB_AUDIT, "c2_arms.json")))["arms"]
    comp_defs = [("LP-SigLIP k=200 (supervised)", "lp_siglip"),
                 ("First-frame DINOv2 k=200 (supervised)", "ff_dino"),
                 ("Delta SigLIP k=200 (supervised)", "delta_siglip")]
    comparison = {}
    for label, arm in comp_defs:
        a = arms[arm]["200"]
        comparison[arm] = dict(
            label=label, k_per_class=200, labelled_train_videos=400, n_draws=a["n_draws"],
            video_auc=a["AUC_v"]["mean"], timed_f1=a["F1"]["mean"],
            onset_auc_mean=a["onset_mean_per_draw"]["mean"],
            onset_auc_ci=[a["onset_video_boot"]["lo"], a["onset_video_boot"]["hi"]],
            base_ref_video_auc=a["base_auc"]["mean"],
            disjoint_video_auc=a["disj_AUC_v"]["mean"], disjoint_timed_f1=a["disj_F1"]["mean"],
            n_disjoint_pos=a["disj_npos"], n_disjoint_neg=a["disj_nneg"],
        )

    res = dict(
        protocol=dict(tolerance_s=E.TOL, onset_min_s=AC.MIN_ONSET, baseline_s=AC.BASE_SEC,
                      disjoint_sim_max=AC.DISJ_SIM, n_test=int(len(te)), n_onset_eligible=int(len(elig)),
                      n_disjoint=int(len(disj)), n_boot=E.N_BOOT,
                      source="frozen configs from results/chosen_config.json; no re-tuning"),
        persistence_and_ablations=out_methods,
        audit_supervised_references=comparison,
    )
    json.dump(res, open(os.path.join(PA_RES, "event_metrics.json"), "w"), indent=1, default=float)

    # generated RESULTS.md section (replaced on rerun)
    rows = []
    for label, key, _ in METHODS:
        m = out_methods[key]
        rows.append(
            f"| {label} | {fmt(m['video_auc'], m['video_auc_ci'])} | "
            f"{fmt(m['onset_auc_mean'], m['onset_auc_ci'])} | {fmt(m['base_ref_video_auc'])} | "
            f"{fmt(m['disjoint_video_auc'], m['disjoint_video_auc_ci'])} | "
            f"{fmt(m['timed_f1'], m['timed_f1_ci'])} | {fmt(m['disjoint_timed_f1'], m['disjoint_timed_f1_ci'])} | "
            f"{fmt(m['contest_f1'])} |")
    for arm in ["lp_siglip", "ff_dino", "delta_siglip"]:
        c_ = comparison[arm]
        rows.append(
            f"| {c_['label']} (audit) | {fmt(c_['video_auc'])} | "
            f"{fmt(c_['onset_auc_mean'], c_['onset_auc_ci'])} | {fmt(c_['base_ref_video_auc'])} | "
            f"{fmt(c_['disjoint_video_auc'])} | {fmt(c_['timed_f1'])} | {fmt(c_['disjoint_timed_f1'])} | n/a |")
    section = "\n".join([
        MARK_START,
        "",
        "## Event-sensitive evaluation (test, frozen configs)",
        "",
        "Generated by `code/event_eval.py` from the frozen configs in `chosen_config.json`; no re-tuning. "
        "Per-frame score: persistent area (DINOv2, pixels) or persistent novelty (CLS). "
        "Definitions follow `paperB/results/audit/AUDIT.md`. Onset AUC: 38 test positives with onset >= 4 s, "
        "bootstrap CI over videos. Base-ref: max_t s - mean(s, t < 2 s). Disjoint: 69 test videos (40 pos / 29 neg) "
        "with scene similarity <= 0.9 to all training videos. Timed F1 is the paper's 2 s tolerance (CI: video "
        "bootstrap). Contest F1 uses the window [g - 5, g + 10]. Audit rows: LP-SigLIP, first-frame DINOv2 and "
        "delta SigLIP at k = 200 per class (all 400 training videos, 10 draws; mean over draws; they are "
        "supervised references, and their F1 is the audit's protocol video F1 at a train-selected threshold).",
        "",
        "| Method | Video AUC [95% CI] | Onset AUC [CI] | Base-ref AUC | Disjoint AUC [CI] | Timed F1 [CI] | Disjoint timed F1 [CI] | Contest F1 |",
        "|---|---|---|---|---|---|---|---|",
        *rows,
        "",
        "Disjoint subset: persistence rows use 40 positives and 29 negatives. Full JSON: `event_metrics.json`.",
        "",
        MARK_END,
    ])
    rp = os.path.join(PA_RES, "RESULTS.md")
    txt = open(rp, encoding="utf-8").read()
    if MARK_START in txt and MARK_END in txt:
        pre = txt.split(MARK_START)[0]
        post = txt.split(MARK_END)[1]
        txt = pre + section + post
    else:
        txt = txt.rstrip() + "\n\n" + section + "\n"
    open(rp, "w", encoding="utf-8").write(txt)
    print("wrote event_metrics.json and RESULTS.md section", flush=True)


if __name__ == "__main__":
    main()
