#!/usr/bin/env python3
"""Trend-robust controls for the Paper B scene-shortcut audit arms (Mivia-IWDD-500).

Run: python3 -I /home/user/SENTINEL-E/mva2027/paperB/code/audit_null.py

Uses the shared core in paperA/code/null_controls.py (fixed-time alarm, time ramp, random score, M1
contrastive onset AUC, M2 time-matched AUC, M3 paired timed-F1 differences). Null rules are chosen on the
400 training videos only. Arms are read from the cached main-study and audit records without refitting:
  k = 200 (mean over the 10 draws): zero-shot SigLIP (calibrated, zero-label), LP SigLIP, LP DINOv2,
      CLAP-style SigLIP, Tip-lite SigLIP, WiSE SigLIP, first-frame SigLIP and DINOv2, delta SigLIP and DINOv2.
  all k (mean over draws): LP SigLIP, first-frame SigLIP, first-frame DINOv2, delta SigLIP, delta DINOv2.
Per-frame series: the causally pooled score P of each arm at its frozen pooling n (the same series the audit
uses). For first-frame probes the frame-0 score is the audit's video score (its timed F1 is reported as in the
audit); M1 and M2 use the same probe applied to every frame (n = 1), as the audit's onset AUC does, and an extra
row applies the frozen threshold to that all-frame series.
Outputs: results/audit/null_controls.json and the 'Trend-robust controls' section of results/audit/AUDIT.md.
"""
import os
import sys
import json
import pickle

PA_CODE = "/home/user/SENTINEL-E/mva2027/paperA/code"
PB_CODE = "/home/user/SENTINEL-E/mva2027/paperB/code"
RES = "/home/user/SENTINEL-E/mva2027/paperB/results/audit"
AUD = "/home/user/mva_cache/paperB/audit"
CACHE = "/home/user/mva_cache/paperB"
for _p in (PA_CODE, PB_CODE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import lib as L  # noqa: E402
import null_controls as NC  # noqa: E402

KS = L.K_SHOT
MODS = ["siglip", "dino"]


def load_arm_records():
    """Returns dict name -> list over k of (k, draws) where draws = list of dict(bundle, bundle_all|None, theta)."""
    arms = {}
    zr = pickle.load(open(f"{CACHE}/zs_record.pkl", "rb"))
    arms["zs_cal"] = {"single": [dict(bundle=zr["bundle_cal"], bundle_all=None, theta=float(zr["zs_cal"]["theta"]))]}
    arms["zs_zero_label"] = {"single": [dict(bundle=zr["bundle_zs0"], bundle_all=None, theta=0.0)]}
    for m in ["lp_siglip", "lp_dino", "clap_siglip", "tip_siglip", "wise_siglip"]:
        arms[m] = {}
        for k in KS:
            recs = pickle.load(open(f"{CACHE}/draws_{m}_k{k}.pkl", "rb"))
            arms[m][k] = [dict(bundle=r["bundle"], bundle_all=None, theta=float(r["theta"]), rec=r) for r in recs]
    for variant in ["ff", "delta"]:
        for mod in MODS:
            name = f"{variant}_{mod}"
            arms[name] = {}
            for k in KS:
                recs = pickle.load(open(f"{AUD}/kshot_{variant}_{mod}_k{k}.pkl", "rb"))
                arms[name][k] = [dict(bundle=r["bundle"], bundle_all=r["bundle_all"], theta=float(r["theta"]), rec=r)
                                 for r in recs]
    return arms


def series_from_bundle(b, V):
    times = [np.asarray(b.times[j], float) for j in range(V)]
    scores = [np.asarray(b.P[j, :len(b.times[j])], float) for j in range(V)]
    return times, scores


def arm_parts(draws, V, times_ref, all_frame=False):
    """Alarm (D, V) and per-frame score lists (D lists) from the draw records.
    all_frame=False: alarm and score from 'bundle'. all_frame=True: score and alarm from 'bundle_all'."""
    alarms, scores = [], []
    for d in draws:
        b = d["bundle_all"] if all_frame else d["bundle"]
        times, sc = series_from_bundle(b, V)
        for j in range(V):
            n = len(times[j])
            assert n >= 1 and np.allclose(times[j], times_ref[j][:n]), j
        alarms.append([NC.first_cross(times[j], sc[j], d["theta"]) for j in range(V)])
        scores.append(sc)
    return np.array(alarms, float), scores


def check_against_audit(draws, alarm, lab, ons):
    """Per draw, the F1 re-derived here must equal the F1 stored by the main study / audit."""
    for d, f in zip(draws, NC.f1_stats(alarm, lab, ons)["f1"]):
        if "rec" in d:
            assert abs(float(d["rec"]["F1"]) - float(f)) < 1e-9, (float(d["rec"]["F1"]), float(f))


def main():
    vids = L.load_videos()
    raw = json.load(open(NC.META))["videos"]
    tr = [i for i, v in enumerate(vids) if v["split"] == "train"]
    te = [i for i, v in enumerate(vids) if v["split"] == "test"]
    assert [vids[i]["name"] for i in te] == [raw[i]["video"] for i in te]
    lab_all = np.array([v["label"] for v in vids], bool)
    ons_all = np.array([v["onset"] if v["label"] else 0.0 for v in vids], float)

    def t_of(i):
        return np.load(f"{L.FEAT}/dinov2_s/{vids[i]['split']}/{vids[i]['name']}.npz")["t"].astype(float)

    times_tr = [t_of(i) for i in tr]
    times_te = [t_of(i) for i in te]
    lab_tr, ons_tr = lab_all[tr], ons_all[tr]
    lab_te, ons_te = lab_all[te], ons_all[te]
    dur_te = [float(raw[i]["label_duration_s"]) for i in te]
    pool = list(ons_all[tr][lab_tr])
    elig = lab_te & (ons_te >= NC.MIN_ONSET)
    assert elig.sum() == 38, int(elig.sum())
    V = len(te)

    ctx = NC.make_ctx(times_te, lab_te, ons_te, dur_te, pool)
    nulls = NC.null_arms(times_tr, lab_tr, ons_tr, times_te)
    ctx["alarm_fixed"] = nulls["fixed"]["alarm"][None]

    rows = []
    fixed_alarm = nulls["fixed"]["alarm"][None]
    fx = NC.f1_stats(fixed_alarm, lab_te, ons_te)
    rows.append(dict(name="Fixed-time alarm (N0 i)", group="null", k=None, n_draws=1,
                     timed=dict(f1=float(fx["f1"][0]), precision=float(fx["precision"][0]),
                                recall=float(fx["recall"][0]), contest_f1=float(fx["contest_f1"][0])),
                     theta=nulls["fixed"]["theta"], train_f1=nulls["fixed"]["train_f1"], M1=None, M2=None,
                     M3_vs_fixed=dict(f1=float(fx["f1"][0]), f1_ref=float(fx["f1"][0]), diff=0.0,
                                      diff_ci=[0.0, 0.0], vs_null="reference")))
    for key, label in [("ramp", "Time ramp s(t)=t (N0 ii)"), ("random", "Random score U(0,1) (N0 iii)")]:
        nd = nulls[key]
        r = NC.evaluate_arm(label, "null", nd["alarm"][None], [nd["scores"]], ctx)
        r.update(k=None, theta=nd["theta"], train_f1=nd["train_f1"])
        rows.append(r)

    # arms
    arms = load_arm_records()
    names_label = {
        "zs_cal": "Zero-shot SigLIP (train-calibrated)", "zs_zero_label": "Zero-shot SigLIP (zero-label)",
        "lp_siglip": "LP SigLIP", "lp_dino": "LP DINOv2", "clap_siglip": "CLAP-style SigLIP",
        "tip_siglip": "Tip-lite SigLIP", "wise_siglip": "WiSE SigLIP",
        "ff_siglip": "First-frame SigLIP (C1)", "ff_dino": "First-frame DINOv2 (C1)",
        "delta_siglip": "Delta SigLIP (C3)", "delta_dino": "Delta DINOv2 (C3)"}
    k200_arms = ["zs_cal", "zs_zero_label", "lp_siglip", "lp_dino", "clap_siglip", "tip_siglip", "wise_siglip",
                 "ff_siglip", "ff_dino", "delta_siglip", "delta_dino"]
    allk_arms = ["lp_siglip", "ff_siglip", "ff_dino", "delta_siglip", "delta_dino"]

    def run_arm(name, label, group, k, draws, all_frame_alarm=False):
        """Standard row: alarm and M1/M2 series from the arm's own score (for first-frame probes the alarm is
        the audit's frame-0 alarm, while M1/M2 use the all-frame probe). all_frame_alarm row: alarm from the
        all-frame series with the same threshold; M1/M2 are identical to the standard row and not repeated."""
        if all_frame_alarm:
            alarm, _ = arm_parts(draws, V, times_te, all_frame=True)
            row = NC.evaluate_arm(label, group, alarm, None, ctx)
        elif draws[0]["bundle_all"] is not None:
            alarm, _ = arm_parts(draws, V, times_te, all_frame=False)
            _, scores = arm_parts(draws, V, times_te, all_frame=True)
            check_against_audit(draws, alarm, lab_te, ons_te)
            row = NC.evaluate_arm(label, group, alarm, scores, ctx)
        else:
            alarm, scores = arm_parts(draws, V, times_te, all_frame=False)
            check_against_audit(draws, alarm, lab_te, ons_te)
            row = NC.evaluate_arm(label, group, alarm, scores, ctx)
        row.update(key=name, k=k, short=names_label[name.replace("_allframe", "")], theta=float(np.mean([d["theta"] for d in draws])))
        return row

    for name in k200_arms:
        is_zs = name.startswith("zs_")
        recs = arms[name]["single"] if is_zs else arms[name][200]
        label = names_label[name] + (" (single run)" if is_zs else " (k=200, mean of 10 draws)")
        rows.append(run_arm(name, label, "k200", None if is_zs else 200, recs))
        if name.startswith("ff_"):
            rows.append(run_arm(name + "_allframe", names_label[name] + " [threshold on all-frame series]",
                                "k200", 200, recs, all_frame_alarm=True))
    for name in allk_arms:
        for k in KS:
            recs = arms[name][k]
            label = f"{names_label[name]} (k={k})"
            rows.append(run_arm(name, label, "allk", k, recs))

    # the k=200 main rows are reported in the k200 group; the all-k rows (including k=200) in the allk group
    NC.add_ramp_verdicts(rows)

    out = dict(
        protocol=dict(tolerance_s=NC.TOL, min_onset_s=NC.MIN_ONSET, n_boot=NC.N_BOOT, seed=NC.SEED,
                      n_test=int(V), n_test_pos=int(lab_te.sum()), n_test_neg=int((~lab_te).sum()),
                      n_onset_eligible=int(elig.sum()), n_pseudo=NC.N_PSEUDO,
                      pseudo_pool_train_pos_onset_ge4=int(sum(1 for o in pool if o >= NC.MIN_ONSET)),
                      negatives_without_admissible_pseudo_onset=int(sum(1 for j, v in ctx["pseudo"].items()
                                                                         if v.size == 0)),
                      source="cached draws_*.pkl, kshot_*.pkl, zs_record.pkl; no refit; null rules chosen on train"),
        rows=rows,
    )
    # consistency with the audit's onset AUC means (c2_arms.json)
    c2 = json.load(open(f"{RES}/c2_arms.json"))["arms"]
    out["consistency"] = {}
    for r in rows:
        if r.get("key") in c2 and r.get("k") is not None and str(r["k"]) in c2[r["key"]]:
            ref = c2[r["key"]][str(r["k"])]["onset_mean_per_draw"]["mean"]
            out["consistency"][f"{r['key']}@{r['k']}"] = dict(ours=r["M1"]["oauc_pos"], audit=ref)
            assert abs(r["M1"]["oauc_pos"] - ref) < 1e-6, (r["key"], r["k"], r["M1"]["oauc_pos"], ref)
    with open(os.path.join(RES, "null_controls.json"), "w", encoding="utf-8") as f:
        json.dump(NC.to_json(out), f, indent=1)
    NC.write_section(os.path.join(RES, "AUDIT.md"), audit_markdown(out))
    print("wrote null_controls.json and AUDIT.md section", flush=True)
    for r in rows:
        m1 = r["M1"]; m2 = r["M2"]; m3 = r["M3_vs_fixed"]
        print(f"{r['name'][:44]:44s} F1 {r['timed']['f1']:.3f} "
              f"dOAUC {m1['delta'] if m1 else 0:+.3f} {NC.fci(m1['delta_ci'], 2) if m1 else ''} "
              f"M2 {m2['auc'] if m2 else 0:.3f} dF1 {m3['diff']:+.3f} {NC.fci(m3['diff_ci'], 2)}", flush=True)


def beat_summary(rows):
    """One line per criterion: arms and k values whose CI excludes the null value (ramp = 0 or 0.5, fixed-time = 0)."""
    def collect(pred):
        groups = {}
        for r in rows:
            if r["M1"] is None and r["M3_vs_fixed"] is None:
                continue
            if r["group"] == "null":
                continue
            if r.get("key", "").endswith("_allframe"):
                continue
            if r["group"] == "k200" and r.get("key") in ("lp_siglip", "ff_siglip", "ff_dino", "delta_siglip", "delta_dino"):
                continue  # these arms are summarised over all k in the allk rows
            if pred(r):
                groups.setdefault(r["short"], []).append(r["k"])
        if not groups:
            return "none"
        parts = []
        for lab, ks in groups.items():
            ks = [k for k in ks if k is not None]
            parts.append(lab + (" (k = " + ", ".join(str(k) for k in ks) + ")" if ks else ""))
        return "; ".join(parts)
    lines = []
    lines.append("- Delta OAUC above 0 (beats the ramp on M1): " + collect(
        lambda r: r["M1"] is not None and r["M1"]["delta_ci"][0] > 0))
    lines.append("- Delta OAUC below 0: " + collect(lambda r: r["M1"] is not None and r["M1"]["delta_ci"][1] < 0))
    lines.append("- M2 above 0.5 (chance): " + collect(lambda r: r["M2"] is not None and r["M2"]["ci"][0] > 0.5))
    lines.append("- M2 below 0.5: " + collect(lambda r: r["M2"] is not None and r["M2"]["ci"][1] < 0.5))
    lines.append("- dF1 vs fixed-time above 0: " + collect(lambda r: r["M3_vs_fixed"]["diff_ci"][0] > 0))
    lines.append("- dF1 vs fixed-time below 0: " + collect(lambda r: r["M3_vs_fixed"]["diff_ci"][1] < 0))
    return lines


def audit_markdown(out):
    rows = out["rows"]
    L_ = [NC.MARK_START, "", "## Trend-robust controls", ""]
    L_.append("Generated by `code/audit_null.py` (JSON: `null_controls.json`). Test split (100 videos: 50 pos, 50 neg). "
              "No refitting: arms are read from the cached draw records. Null rules (fixed-time t0 on a 0.5 s grid, "
              "random-score theta on a 0.01 grid) are chosen on the 400 training videos by timed F1 (first maximiser), "
              "with the same code as Paper A (`paperA/code/null_controls.py`). Elapsed time for M2 and for the ramp is "
              "the nominal 2-fps grid round(2t)/2; alarm times and F1 use the sample timestamps.")
    L_.append("")
    L_.append("Definitions. Per-frame series: the causally pooled score P of each arm at its frozen pooling n. "
              "M1 OAUC_pos: mean over the 38 test positives with onset >= 4 s of the within-video AUC (frames t >= onset "
              "vs t < onset - 2 s). OAUC_neg: each of the 50 test negatives scored with 20 pseudo-onsets drawn (seed 0) from "
              "the 156 train positive onsets >= 4 s and restricted to pseudo-onset <= duration - 1 s; averaged per video, "
              "then over videos. Delta = OAUC_pos - OAUC_neg; 95% CI from 2000 resamples of positives and negatives "
              "independently. For the 10-draw arms, per-video values are averaged over draws before resampling. "
              "M2: pooled frames of positives (t >= onset) and all negatives; AUC per 1-s bin of elapsed time, weighted by "
              "positive frames; 2000 video resamples, averaged over draws. M3: timed F1 (2 s tolerance) of the arm minus the "
              "fixed-time alarm, paired video resamples (2000). Chance and ramp references: M2 = 0.5 (chance; the ramp row "
              "gives its own value), Delta = 0 (ramp, random), dF1 = 0 (fixed-time).")
    L_.append("")
    L_.append("First-frame probes: the audit's video score is the frame-0 score, so its timed F1 (row without suffix) is an "
              "alarm at t = 0 only. The row marked [threshold on all-frame series] applies the same frozen threshold to the "
              "all-frame series (n = 1) and is the meaningful timed comparison; its M1 and M2 are those of the standard row.")
    L_.append("")
    L_.append("Reading the controls. M1 compares each positive with its own video's negative-style pseudo-onsets, so it removes "
              "scene identity and any shared time trend; it is the event-specific control. M2 removes the time trend but still "
              "compares different videos at the same elapsed time, so a scene-level class difference still raises it. This is "
              "why the frame-0 and LP probes have M2 near 0.9 while their onset AUCs are near 0.5: M2 alone does not certify "
              "event sensitivity.")
    L_.append("")
    L_.append("### Table B1. k = 200 arms (mean over 10 draws where applicable)")
    L_.append("")
    L_.append("| Arm | Timed F1 | Contest F1 | OAUC_pos [95% CI] | OAUC_neg [95% CI] | Delta OAUC [95% CI] | M2 AUC [95% CI] | dF1 vs fixed-time [95% CI] |")
    L_.append("|---|---|---|---|---|---|---|---|")
    for r in rows:
        if r["group"] == "allk" or (r["group"] == "k200" and r["k"] not in (200, None)):
            continue
        m1, m2, m3 = r["M1"], r["M2"], r["M3_vs_fixed"]
        if m1 is None:
            L_.append(f"| {r['name']} | {NC.fmt(r['timed']['f1'])} | {NC.fmt(r['timed']['contest_f1'])} | n/a | n/a | n/a | n/a | "
                      f"{NC.fmt(m3['diff'])} [{NC.fci(m3['diff_ci'], 2)}] |")
            continue
        L_.append(f"| {r['name']} | {NC.fmt(r['timed']['f1'])} | {NC.fmt(r['timed']['contest_f1'])} | "
                  f"{NC.fmt(m1['oauc_pos'])} [{NC.fci(m1['oauc_pos_ci'], 2)}] | "
                  f"{NC.fmt(m1['oauc_neg'])} [{NC.fci(m1['oauc_neg_ci'], 2)}] | "
                  f"{NC.fmt(m1['delta'])} [{NC.fci(m1['delta_ci'], 2)}] | "
                  f"{NC.fmt(m2['auc'])} [{NC.fci(m2['ci'], 2)}] | "
                  f"{NC.fmt(m3['diff'])} [{NC.fci(m3['diff_ci'], 2)}] |")
    L_.append("")
    L_.append("### Table B2. All-k rows (LP SigLIP, first-frame SigLIP and DINOv2, delta SigLIP and DINOv2)")
    L_.append("")
    L_.append("| Arm | k | Delta OAUC [95% CI] | M2 AUC [95% CI] | dF1 vs fixed-time [95% CI] | Timed F1 |")
    L_.append("|---|---|---|---|---|---|")
    for r in rows:
        if r["group"] != "allk":
            continue
        m1, m2, m3 = r["M1"], r["M2"], r["M3_vs_fixed"]
        L_.append(f"| {r['name'].rsplit(' (k=', 1)[0]} | {r['k']} | {NC.fmt(m1['delta'])} [{NC.fci(m1['delta_ci'], 2)}] | "
                  f"{NC.fmt(m2['auc'])} [{NC.fci(m2['ci'], 2)}] | {NC.fmt(m3['diff'])} [{NC.fci(m3['diff_ci'], 2)}] | "
                  f"{NC.fmt(r['timed']['f1'])} |")
    L_.append("")
    L_.append("Fixed-time alarm: t0 = %.1f s (train timed F1 %.3f; test timed F1 %.3f). Random score: theta = %.2f." % (
        [r for r in rows if r["name"].startswith("Fixed")][0]["theta"],
        [r for r in rows if r["name"].startswith("Fixed")][0]["train_f1"],
        [r for r in rows if r["name"].startswith("Fixed")][0]["timed"]["f1"],
        [r for r in rows if r["name"].startswith("Random")][0]["theta"]))
    L_.append("")
    L_.append("### Which arms beat the nulls (CI excludes the null value), summarised over k")
    L_.append("")
    for line in beat_summary(rows):
        L_.append(line)
    L_.append("")
    L_.append(NC.MARK_END)
    return "\n".join(L_)


if __name__ == "__main__":
    main()
