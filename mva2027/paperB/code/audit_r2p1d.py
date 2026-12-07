#!/usr/bin/env python3
"""R(2+1)D arms at k = 200 for the Paper B scene-shortcut audit (Mivia-IWDD-500).

Run: python3 -I /home/user/SENTINEL-E/mva2027/paperB/code/audit_r2p1d.py

Arms (k = 200, all 400 train videos per draw, the 10 shared draws and the same selection code as the main study):
  LP R(2+1)D          : s02_run.py method lp_r2p1d (run through its CLI if the draw cache is missing)
  First-frame R(2+1)D : audit_kshot.run_one('ff', 'r2p1d', 200)  (frame-0 probe, C1)
  Delta R(2+1)D       : audit_kshot.run_one('delta', 'r2p1d', 200) (de-biased delta probe, C3)
Metrics, computed with the functions of the existing audit code (imported, not modified):
  video AUC and protocol timed F1 at the train-frozen threshold (audit_c2 / s02_run definitions);
  within-video onset AUC (audit_c2 metric (a), audit_common.onset_aucs);
  M1 (Delta OAUC), M2 (time-matched AUC) and M3 (paired dF1 vs fixed-time alarm) from paperA null_controls,
  with the row conventions of audit_null.py (first-frame rows: frame-0 alarm, all-frame scores for M1/M2).
Selection uses train videos only; the test split (100 videos) is scored once with the frozen choices.
Reference rows for the SigLIP and DINOv2 arms at k = 200 are copied from results/audit/null_controls.json and
c2_arms.json (not recomputed).
Outputs: results/audit/r2p1d.json and the section delimited by R2P1D markers in results/audit/AUDIT.md.
"""
import os
import sys
import json
import pickle
import subprocess

PB_CODE = "/home/user/SENTINEL-E/mva2027/paperB/code"
PA_CODE = "/home/user/SENTINEL-E/mva2027/paperA/code"
RES = "/home/user/SENTINEL-E/mva2027/paperB/results/audit"
for _p in (PB_CODE, PA_CODE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import lib as L  # noqa: E402
import null_controls as NC  # noqa: E402
import audit_common as AC  # noqa: E402
import audit_kshot as KS  # noqa: E402

K200 = 200
MOD = "r2p1d"
MARK_START = "<!-- r2p1d-arms:start -->"
MARK_END = "<!-- r2p1d-arms:end -->"


def ensure_lp_draws():
    path = f"{L.CACHE}/draws_lp_r2p1d_k{K200}.pkl"
    if not os.path.exists(path):
        subprocess.run([sys.executable, "-I", "s02_run.py", "--methods", "lp_r2p1d", "--ks", str(K200)],
                       cwd=PB_CODE, check=True)
    return pickle.load(open(path, "rb"))


def ensure_kshot(variant, V, FE, y, onset, tr, te, ctx):
    path = f"{AC.AUD}/kshot_{variant}_{MOD}_k{K200}.pkl"
    if not os.path.exists(path):
        recs = KS.run_one(variant, MOD, K200, V, FE, y, onset, tr, te, ctx)
        with open(path + ".tmp", "wb") as f:
            pickle.dump(recs, f)
        os.replace(path + ".tmp", path)
    return pickle.load(open(path, "rb"))


def series(b, V):
    times = [np.asarray(b.times[j], float) for j in range(V)]
    scores = [np.asarray(b.P[j, :len(b.times[j])], float) for j in range(V)]
    return times, scores


def arm_alarm_scores(draws, V, all_frame=False):
    """Alarms (D, V) and per-frame score lists from the draw records (standard or all-frame bundle)."""
    alarms, scores = [], []
    for d in draws:
        b = d["bundle_all"] if all_frame else d["bundle"]
        times, sc = series(b, V)
        alarms.append([NC.first_cross(times[j], sc[j], d["theta"]) for j in range(V)])
        scores.append(sc)
    return np.array(alarms, float), scores


def check_f1(draws, alarm, lab, ons):
    """The F1 re-derived from the stored alarms must equal the F1 stored by the audit code."""
    for d, f in zip(draws, NC.f1_stats(alarm, lab, ons)["f1"]):
        assert abs(float(d["F1"]) - float(f)) < 1e-9, (float(d["F1"]), float(f))


def ms(x):
    x = np.asarray(x, float)
    return dict(mean=float(x.mean()), sd=float(x.std(ddof=1)) if len(x) > 1 else 0.0, per_draw=[float(v) for v in x])


def main():
    V_all = L.load_videos()
    split = np.array([v["split"] for v in V_all])
    tr = np.where(split == "train")[0]
    te = np.where(split == "test")[0]
    y = np.array([v["label"] for v in V_all], bool)
    onset = np.array([v["onset"] for v in V_all], float)     # NaN for negatives, as in AC.env()
    lab_all = y
    ons_all = np.where(y, onset, 0.0)
    lab_tr, ons_tr = lab_all[tr], ons_all[tr]
    lab_te, ons_te = lab_all[te], ons_all[te]
    raw = json.load(open(NC.META))["videos"]
    dur_te = [float(raw[i]["label_duration_s"]) for i in te]
    assert [V_all[i]["name"] for i in te] == [raw[i]["video"] for i in te]

    def t_of(i, mod):
        return np.load(f"{L.FEAT}/{mod}/{V_all[i]['split']}/{V_all[i]['name']}.npz")["t"].astype(float)

    times_tr = [t_of(i, "dinov2_s") for i in tr]
    times_te = [t_of(i, "dinov2_s") for i in te]
    for i in te:                                   # R(2+1)D timestamps equal the DINOv2 timestamps
        assert np.allclose(t_of(i, MOD), t_of(i, "dinov2_s"))
    V = len(te)
    elig = lab_te & (ons_te >= NC.MIN_ONSET)
    assert elig.sum() == 38, int(elig.sum())
    pool = list(ons_all[tr][lab_tr])

    ctx = NC.make_ctx(times_te, lab_te, ons_te, dur_te, pool)
    nulls = NC.null_arms(times_tr, lab_tr, ons_tr, times_te)
    ctx["alarm_fixed"] = nulls["fixed"]["alarm"][None]
    fixed_row = NC.evaluate_arm("Fixed-time alarm (N0 i)", "null", nulls["fixed"]["alarm"][None], None, ctx)
    fixed_row.update(theta=nulls["fixed"]["theta"])

    # ---------------- arm records (train-only selection; test scored once)
    lp_draws = ensure_lp_draws()
    FE = {MOD: L.load_feats(MOD, V_all)}
    tz_ctx = AC.text_ctx()
    ff_draws = ensure_kshot("ff", V_all, FE, y, onset, tr, te, tz_ctx)
    dl_draws = ensure_kshot("delta", V_all, FE, y, onset, tr, te, tz_ctx)
    assert len(lp_draws) == len(ff_draws) == len(dl_draws) == L.N_DRAWS
    elig_pos = AC.onset_eligible(te, y, onset)

    def c2a(draws):
        """Within-video onset AUC (audit_c2 metric (a)) averaged over draws; per-video means for the CI."""
        per_draw = []
        for d in draws:
            Ba = d["bundle_all"] if d.get("bundle_all") is not None else d["bundle"]
            per_draw.append(float(np.nanmean(AC.onset_aucs(Ba, elig_pos))))
        return ms(per_draw)

    def row(name, draws, alarm, scores, extra=None):
        ev = NC.evaluate_arm(name, "k200", alarm, scores, ctx)
        ev.update(key=name, k=K200, n_draws=len(draws))
        ev["video_auc"] = ms([d["AUC_v"] for d in draws])
        ev["timed_f1_check"] = ms(ev["f1_per_draw"])
        ev["hyper"] = [str(d.get("hyper", d.get("C"))) for d in draws]
        ev["n_pool"] = [int(d["n"]) for d in draws]
        ev["theta"] = [float(d["theta"]) for d in draws]
        ev["onset_c2a"] = c2a(draws)
        if extra:
            ev.update(extra)
        return ev

    rows = []
    # LP R(2+1)D (standard bundle for alarms and M1/M2)
    alarm, scores = arm_alarm_scores(lp_draws, V)
    check_f1(lp_draws, alarm, lab_te, ons_te)
    rows.append(row("LP R(2+1)D", lp_draws, alarm, scores))

    # First-frame R(2+1)D: alarm = frame-0 score (audit convention); M1/M2 on the all-frame probe
    alarm0, _ = arm_alarm_scores(ff_draws, V)
    check_f1(ff_draws, alarm0, lab_te, ons_te)
    _, scores_all = arm_alarm_scores(ff_draws, V, all_frame=True)
    rows.append(row("First-frame R(2+1)D (C1)", ff_draws, alarm0, scores_all))

    # First-frame R(2+1)D, frozen threshold applied to the all-frame series (the timed comparison)
    alarm_all, _ = arm_alarm_scores(ff_draws, V, all_frame=True)
    rows.append(row("First-frame R(2+1)D [threshold on all-frame series]", ff_draws, alarm_all, scores_all))

    # Delta R(2+1)D (standard bundle; bundle_all equals bundle for this variant)
    alarm, scores = arm_alarm_scores(dl_draws, V)
    check_f1(dl_draws, alarm, lab_te, ons_te)
    rows.append(row("Delta R(2+1)D (C3)", dl_draws, alarm, scores))

    # ---------------- reference rows (copied, k = 200, from the existing audit outputs)
    nc = json.load(open(f"{RES}/null_controls.json"))
    c2 = json.load(open(f"{RES}/c2_arms.json"))["arms"]
    ref_keys = [("lp_siglip", "LP SigLIP"), ("lp_dino", "LP DINOv2"),
                ("ff_siglip", "First-frame SigLIP (C1)"), ("ff_dino", "First-frame DINOv2 (C1)"),
                ("delta_siglip", "Delta SigLIP (C3)"), ("delta_dino", "Delta DINOv2 (C3)")]
    refs = []
    for key, label in ref_keys:
        r = [x for x in nc["rows"] if x.get("key") == key and x.get("k") == K200][0]
        c = c2[key][str(K200)]
        refs.append(dict(name=label, key=key, k=K200, timed=r["timed"], M1=r["M1"], M2=r["M2"],
                         M3_vs_fixed=r["M3_vs_fixed"], video_auc=c["AUC_v"], onset_c2a=c["onset_mean_per_draw"],
                         timed_f1_sd=c["F1"]["sd"], n_draws=c["n_draws"]))
    refs.insert(0, dict(name="Fixed-time alarm (N0 i)", key="fixed", k=None, timed=fixed_row["timed"],
                        M1=None, M2=None, M3_vs_fixed=fixed_row["M3_vs_fixed"], theta=nulls["fixed"]["theta"],
                        train_f1=nulls["fixed"]["train_f1"]))

    out = dict(
        protocol=dict(k=K200, n_draws=L.N_DRAWS, n_train=int(len(tr)), n_test=int(V),
                      n_test_pos=int(lab_te.sum()), n_test_neg=int((~lab_te).sum()),
                      n_onset_eligible=int(elig.sum()), n_pseudo=NC.N_PSEUDO,
                      tolerance_s=NC.TOL, min_onset_s=NC.MIN_ONSET, n_boot=NC.N_BOOT, seed=NC.SEED,
                      feature_dim=int(FE[MOD][0]["X"].shape[1]), fps_nominal=2,
                      note="selection on train only; test scored once; no refit on test"),
        arms=rows,
        references_k200=refs,
    )
    # consistency: LP R(2+1)D onset AUC (M1 positives) equals audit_c2 metric (a) on the same draws
    out["consistency"] = dict(lp_r2p1d_M1_oauc_pos=rows[0]["M1"]["oauc_pos"],
                              lp_r2p1d_c2a_onset_mean=rows[0]["onset_c2a"]["mean"])
    assert abs(rows[0]["M1"]["oauc_pos"] - rows[0]["onset_c2a"]["mean"]) < 1e-6

    with open(os.path.join(RES, "r2p1d.json"), "w", encoding="utf-8") as f:
        json.dump(NC.to_json(out), f, indent=1)
    write_section(os.path.join(RES, "AUDIT.md"), audit_markdown(out, fixed_row))
    print("wrote r2p1d.json and AUDIT.md section", flush=True)
    for r in rows:
        print(f"{r['name'][:46]:46s} vidAUC {r['video_auc']['mean']:.3f} F1 {r['timed']['f1']:.3f} "
              f"OAUC {r['M1']['oauc_pos']:.3f} dOAUC {r['M1']['delta']:+.3f} M2 {r['M2']['auc']:.3f} "
              f"dF1 {r['M3_vs_fixed']['diff']:+.3f}", flush=True)


def write_section(path, section):
    txt = open(path, encoding="utf-8").read()
    if MARK_START in txt and MARK_END in txt:
        pre = txt.split(MARK_START)[0]
        post = txt.split(MARK_END)[1]
        txt = pre + section + post
    else:
        txt = txt.rstrip() + "\n\n" + section + "\n"
    open(path, "w", encoding="utf-8").write(txt)


def audit_markdown(out, fixed_row):
    f = NC.fmt
    fc = NC.fci
    rows, refs = out["arms"], out["references_k200"]
    S = [MARK_START, "", "## R(2+1)D arms at k = 200", ""]
    S.append("Generated by `code/audit_r2p1d.py` (JSON: `r2p1d.json`). Same protocol as the other arms: 10 shared draws "
             "(`s02_run.draw_ids`), 400 train videos per draw, selection by inner stratified CV on the train subset, one "
             "test scoring (100 videos: 50 pos, 50 neg). R(2+1)D features are 512-d at 2 fps with the same timestamps as "
             "the DINOv2 features. This section adds the R(2+1)D arms at k = 200 only; the all-k rows above are still "
             "SigLIP and DINOv2 only. This section supersedes the statement in the definitions above that R(2+1)D rows are absent, for k = 200 only.")
    S.append("")
    S.append("Columns: video AUC and timed F1 are mean over the 10 draws (sd in brackets). OAUC_pos, Delta OAUC, M2 and dF1 "
             "follow the trend-robust controls above (M1 = onset AUC with pseudo-onset negatives, M2 = time-matched AUC, "
             "dF1 = paired timed-F1 difference to the fixed-time alarm, 95% CIs from 2000 resamples). The onset AUC of the "
             "audit_c2 metric (a) is given in the last column and equals OAUC_pos on the same draws.")
    S.append("")
    S.append("### Table R1. R(2+1)D arms at k = 200 with reference rows")
    S.append("")
    S.append("| Arm | Video AUC | Timed F1 | OAUC_pos [95% CI] | Delta OAUC [95% CI] | M2 AUC [95% CI] | dF1 vs fixed-time [95% CI] | Onset AUC (c2a) |")
    S.append("|---|---|---|---|---|---|---|---|")
    for r in rows:
        va, t = r["video_auc"], r["timed"]
        S.append(f"| {r['name']} | {f(va['mean'])} ({f(va['sd'])}) | {f(t['f1'])} ({f(r['timed_f1_check']['sd'])}) | "
                 f"{f(r['M1']['oauc_pos'])} [{fc(r['M1']['oauc_pos_ci'], 2)}] | "
                 f"{f(r['M1']['delta'])} [{fc(r['M1']['delta_ci'], 2)}] | "
                 f"{f(r['M2']['auc'])} [{fc(r['M2']['ci'], 2)}] | "
                 f"{f(r['M3_vs_fixed']['diff'])} [{fc(r['M3_vs_fixed']['diff_ci'], 2)}] | "
                 f"{f(r['onset_c2a']['mean'])} |")
    for r in refs:
        if r["key"] == "fixed":
            S.append(f"| {r['name']} | n/a | {f(r['timed']['f1'])} | n/a | n/a | n/a | n/a | n/a |")
            continue
        va, t = r["video_auc"], r["timed"]
        m1, m2, m3 = r["M1"], r["M2"], r["M3_vs_fixed"]
        S.append(f"| {r['name']} (reference, k = 200) | {f(va['mean'])} ({f(va['sd'])}) | "
                 f"{f(t['f1'])} ({f(r['timed_f1_sd'])}) | "
                 f"{f(m1['oauc_pos'])} [{fc(m1['oauc_pos_ci'], 2)}] | {f(m1['delta'])} [{fc(m1['delta_ci'], 2)}] | "
                 f"{f(m2['auc'])} [{fc(m2['ci'], 2)}] | {f(m3['diff'])} [{fc(m3['diff_ci'], 2)}] | "
                 f"{f(r['onset_c2a']['mean'])} |")
    S.append("")
    S.append("Reference rows are copied from `null_controls.json` and `c2_arms.json` (k = 200, not recomputed). The "
             "first-frame rows use the frame-0 alarm for timed F1 and the all-frame probe for M1 and M2. The row marked "
             "[threshold on all-frame series] is the timed comparison for first-frame probes.")
    S.append("")
    S.append("Selected hyper-parameters per draw (LP: C; first-frame and delta: C and pooling n, n = 1 for first-frame):")
    S.append("")
    for r in rows:
        S.append(f"- {r['name']}: C = {', '.join(r['hyper'])}; n = {', '.join(str(v) for v in r['n_pool'])}; frozen theta = "
                 + ", ".join(f"{x:.3f}" for x in r["theta"]))
    S.append("")
    fx = refs[0]
    S.append("Fixed-time alarm: t0 = %.1f s (train timed F1 %.3f; test timed F1 %.3f)." % (
        fx["theta"], fx["train_f1"], fx["timed"]["f1"]))
    S.append("")
    S.append(MARK_END)
    return "\n".join(S)


if __name__ == "__main__":
    main()
