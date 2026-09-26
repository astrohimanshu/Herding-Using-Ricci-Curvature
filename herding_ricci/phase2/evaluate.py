"""Run-level evaluation protocol shared by the Phase 2 rungs.

Positives : ramp runs, score = max detector statistic in [t_c - 60, t_c).
Negatives : control runs, score = max statistic in [T - 60, T)  ("hard", matched J range)
            or in the same calendar window [t_c - 60, t_c)     ("easy").
Thresholds: set on *calibration* control runs so that 10 % of them raise a false alarm
            anywhere in the run; everything reported comes from *test* seeds only."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .detectors import first_alarm


def auroc(pos, neg):
    """Mann-Whitney AUROC with tie handling; NaN scores are treated as -inf."""
    pos = np.nan_to_num(np.asarray(pos, float), nan=-np.inf)
    neg = np.nan_to_num(np.asarray(neg, float), nan=-np.inf)
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def auroc_ci(pos, neg, n_boot=1000, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed)
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    vals = []
    for _ in range(n_boot):
        p = rng.choice(pos, len(pos), replace=True)
        n = rng.choice(neg, len(neg), replace=True)
        vals.append(auroc(p, n))
    lo, hi = np.nanpercentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def window_max(ts, score, lo, hi):
    """Max of score over snapshot times lo <= t < hi (NaN if no finite value)."""
    m = (ts >= lo) & (ts < hi)
    s = np.asarray(score, float)[m]
    s = s[np.isfinite(s)]
    return float(s.max()) if len(s) else np.nan


def calibrate_threshold(run_max_scores, fa_rate=0.10):
    """Threshold such that a fraction fa_rate of calibration control runs exceed it."""
    v = np.nan_to_num(np.asarray(run_max_scores, float), nan=-np.inf)
    v = v[np.isfinite(v)]
    return float(np.quantile(v, 1.0 - fa_rate)) if len(v) else np.inf


def evaluate_detector(runs, detector_key, t_c, T, cal_mask, win=60, fa_rate=0.10,
                      seed=0, pos_ref="tc"):
    """runs: list of dicts with keys
         ts, score_ramp, score_ctrl (arrays over snapshots), tau_obs_ramp (day or None)
       cal_mask: boolean array, True for calibration seeds.
       pos_ref: "tc" scores positives in [t_c - win, t_c); "tau_obs" uses each run's own
                observed tipping day instead (for first-order, stochastic jumps).
    Returns a one-row dict of metrics computed on the test seeds only."""
    runs = list(runs)
    cal_mask = np.asarray(cal_mask, bool)
    test = [r for r, c in zip(runs, cal_mask) if not c]
    cal = [r for r, c in zip(runs, cal_mask) if c]

    # --- threshold from calibration controls (whole-run max => per-run false alarm) ---
    thr = calibrate_threshold([np.nanmax(np.nan_to_num(r["score_ctrl"], nan=-np.inf))
                               for r in cal], fa_rate)

    def ref(r):
        return r["tau_obs_ramp"] if (pos_ref == "tau_obs" and r["tau_obs_ramp"] is not None) else t_c
    pos = [window_max(r["ts"], r["score_ramp"], ref(r) - win, ref(r)) for r in test]
    neg_hard = [window_max(r["ts"], r["score_ctrl"], T - win, T) for r in test]
    neg_easy = [window_max(r["ts"], r["score_ctrl"], t_c - win, t_c) for r in test]

    au_h = auroc(pos, neg_hard)
    au_e = auroc(pos, neg_easy)
    ci_h = auroc_ci(pos, neg_hard, seed=seed)
    ci_e = auroc_ci(pos, neg_easy, seed=seed)

    alarms = [first_alarm(r["ts"], r["score_ramp"], thr) for r in test]
    refs = [ref(r) for r in test]
    det_window = np.mean([a is not None and rf - win <= a < rf for a, rf in zip(alarms, refs)])
    det_before = np.mean([a is not None and a < rf for a, rf in zip(alarms, refs)])
    leads = np.array([t_c - a for a in alarms if a is not None and a < t_c], float)
    leads_obs = np.array([r["tau_obs_ramp"] - a for r, a in zip(test, alarms)
                          if a is not None and r["tau_obs_ramp"] is not None
                          and a < r["tau_obs_ramp"]], float)
    fa_test = np.mean([first_alarm(r["ts"], r["score_ctrl"], thr) is not None for r in test])
    early_fa = np.mean([a is not None and a < rf - win for a, rf in zip(alarms, refs)])

    def med_iqr(v):
        if len(v) == 0:
            return (np.nan, np.nan, np.nan)
        return (float(np.median(v)), *map(float, np.percentile(v, [25, 75])))

    l_med, l_q1, l_q3 = med_iqr(leads)
    o_med, o_q1, o_q3 = med_iqr(leads_obs)
    return dict(detector=detector_key, positives_ref=pos_ref, n_test=len(test), n_cal=len(cal), threshold=thr,
                auroc_hard=au_h, auroc_hard_lo=ci_h[0], auroc_hard_hi=ci_h[1],
                auroc_easy=au_e, auroc_easy_lo=ci_e[0], auroc_easy_hi=ci_e[1],
                detection_rate_window=float(det_window),
                detection_rate_before_tc=float(det_before),
                early_alarm_rate=float(early_fa),
                lead_tc_median=l_med, lead_tc_q1=l_q1, lead_tc_q3=l_q3,
                lead_tauobs_median=o_med, lead_tauobs_q1=o_q1, lead_tauobs_q3=o_q3,
                fa_rate_test_controls=float(fa_test))


def evaluation_table(rows):
    return pd.DataFrame(rows)
