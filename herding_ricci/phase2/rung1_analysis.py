"""Rung 1 analysis: load the ensemble, score detectors, evaluate, and draw the figures.

Everything here is deterministic given the saved per-seed files; the notebook calls these
functions and writes tables/figures through its save helpers."""

from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import detectors as det
from . import evaluate as ev
from . import ews

SERIES_COLS = ["nedge", "mass", "kplus", "beta", "kall"]
# signal name -> (source, column, sign, description, sd_floor)
# sign = +1 means an increase is the herding-side signal; sd_floor is the minimum baseline
# standard deviation for the z-score, in the units of the signal (~1 % of its natural scale).
SIGNALS = {
    "curv_mass":   ("primary", "mass",  +1, r"positive-curvature mass $m^+$ (Phase 1 alarm series)", 0.005),
    "curv_kplus":  ("primary", "kplus", +1, r"strict mean $\bar\kappa^+_{OR}$ over $E^+$", 0.005),
    "curv_kall":   ("primary", "kall",  +1, r"mean curvature over all edges $\bar\kappa_{OR}$", 0.005),
    "curv_beta_decline": ("primary", "beta", -1, r"decline of the bridge fraction $\beta^-$", 0.01),
    "graph_nedge": ("primary", "nedge", +1, "edge count of the agreement graph (density baseline)", 5.0),
    "ews_var":     ("M", "var",   +1, "rolling variance of $M(t)$, 30-day window (critical slowing down)", 1e-4),
    "ews_ac1":     ("M", "ac1",   +1, "rolling lag-1 autocorrelation of $M(t)$, 30-day window", 0.01),
    "ews_absM":    ("M", "absM",  +1, "7-day mean of $|M(t)|$ (watching the order parameter itself)", 0.005),
}
DETECTORS = ["zscore", "cusum"]


def load_ensemble(res_dir):
    """Return (config, list of per-seed dicts) for one Δ directory."""
    res_dir = Path(res_dir)
    cfg = json.loads((res_dir / "config.json").read_text())
    runs = []
    for f in sorted(glob.glob(str(res_dir / "seed*.npz"))):
        d = np.load(f)
        r = dict(seed=int(d["seed"]), ts=d["ts"], h=d["h"],
                 M_ramp=d["M_ramp"], M_ctrl=d["M_ctrl"],
                 J_ramp=d["J_ramp"], J_ctrl=d["J_ctrl"],
                 tau_obs_ramp=None if int(d["tau_obs_ramp"]) < 0 else int(d["tau_obs_ramp"]),
                 tau_obs_ctrl=None if int(d["tau_obs_ctrl"]) < 0 else int(d["tau_obs_ctrl"]))
        for cond in ("ramp", "ctrl"):
            for tag in ("primary", "active"):
                arr = d[f"series_{cond}_{tag}"]
                r[f"{cond}_{tag}"] = {c: arr[:, k] for k, c in enumerate(SERIES_COLS)}
        runs.append(r)
    return cfg, runs


def indicator_series(run, cond, signal, agreement="primary"):
    """The raw indicator on the snapshot grid, oriented so that an increase = herding side."""
    src, col, sign, _, _ = SIGNALS[signal]
    ts = run["ts"]
    if src == "M":
        M = run[f"M_{cond}"]
        if col == "var":
            daily = ews.rolling_variance(M, 30)
        elif col == "ac1":
            daily = ews.rolling_ac1(M, 30)
        else:
            c = np.cumsum(np.insert(np.abs(M), 0, 0.0))
            daily = np.full(len(M), np.nan)
            daily[6:] = (c[7:] - c[:-7]) / 7
        x = ews.sample_at(ts, daily)
    else:
        x = run[f"{cond}_{agreement}"][col]
    return sign * np.asarray(x, float)


def score_runs(runs, signal, agreement="primary"):
    """Attach detector statistics for one (signal, agreement) to every run.
    Returns dict detector -> list of {ts, score_ramp, score_ctrl, tau_obs_ramp}."""
    out = {d: [] for d in DETECTORS}
    floor = SIGNALS[signal][4]
    for r in runs:
        sr = det.scores_for(indicator_series(r, "ramp", signal, agreement), sd_floor=floor)
        sc = det.scores_for(indicator_series(r, "ctrl", signal, agreement), sd_floor=floor)
        for d in DETECTORS:
            out[d].append(dict(ts=r["ts"], score_ramp=sr[d], score_ctrl=sc[d],
                               tau_obs_ramp=r["tau_obs_ramp"]))
    return out


def full_evaluation(runs, t_c, T, cal_mask, agreements=("primary", "active"), fa_rate=0.10, pos_ref="tc"):
    rows = []
    for agr in agreements:
        for sig, (src, col, sign, desc, _floor) in SIGNALS.items():
            if src == "M" and agr != "primary":
                continue                       # baselines do not depend on the agreement definition
            scored = score_runs(runs, sig, agr)
            for d in DETECTORS:
                row = ev.evaluate_detector(scored[d], d, t_c, T, cal_mask, fa_rate=fa_rate, pos_ref=pos_ref)
                row.update(signal=sig, agreement=agr if src != "M" else "n/a", family=
                           "GeomHerd" if sig.startswith("curv") else ("graph" if sig.startswith("graph") else "baseline"),
                           description=desc)
                rows.append(row)
    cols = ["family", "signal", "agreement", "detector", "positives_ref", "n_cal", "n_test", "threshold",
            "auroc_hard", "auroc_hard_lo", "auroc_hard_hi", "auroc_easy", "auroc_easy_lo",
            "auroc_easy_hi", "detection_rate_window", "detection_rate_before_tc", "early_alarm_rate",
            "lead_tc_median", "lead_tc_q1", "lead_tc_q3", "lead_tauobs_median", "lead_tauobs_q1",
            "lead_tauobs_q3", "fa_rate_test_controls", "description"]
    return pd.DataFrame(rows)[cols]


def tipping_summary(runs, t_c):
    tr = np.array([r["tau_obs_ramp"] if r["tau_obs_ramp"] is not None else -1 for r in runs])
    tcn = np.array([r["tau_obs_ctrl"] if r["tau_obs_ctrl"] is not None else -1 for r in runs])
    tipped = tr[tr >= 0]
    return dict(n_seeds=len(runs), ramp_tip_rate=float((tr >= 0).mean()),
                ctrl_tip_rate=float((tcn >= 0).mean()),
                tau_obs_median=float(np.median(tipped)) if len(tipped) else np.nan,
                tau_obs_q1=float(np.percentile(tipped, 25)) if len(tipped) else np.nan,
                tau_obs_q3=float(np.percentile(tipped, 75)) if len(tipped) else np.nan,
                tau_obs_minus_tc_median=float(np.median(tipped - t_c)) if len(tipped) else np.nan)


def per_seed_table(runs, agreement="primary"):
    rows = []
    for r in runs:
        for cond in ("ramp", "ctrl"):
            S = r[f"{cond}_{agreement}"]
            rows.append(dict(seed=r["seed"], condition=cond,
                             tau_obs=r[f"tau_obs_{cond}"],
                             absM_final50=float(np.abs(r[f"M_{cond}"][-50:]).mean()),
                             mass_max=float(S["mass"].max()), nedge_max=float(S["nedge"].max()),
                             beta_first20=float(S["beta"][:20].mean()),
                             kplus_max=float(S["kplus"].max())))
    return pd.DataFrame(rows)


def ensemble_mean_series(runs, agreement="primary"):
    """Mean and IQR over seeds of every series and baseline, on the snapshot grid."""
    ts = runs[0]["ts"]
    rows = []
    for cond in ("ramp", "ctrl"):
        for sig in SIGNALS:
            X = np.array([indicator_series(r, cond, sig, agreement) for r in runs])
            sign = SIGNALS[sig][2]
            X = X * sign                       # store the natural orientation
            for k, t in enumerate(ts):
                col = X[:, k]
                col = col[np.isfinite(col)]
                if len(col) == 0:
                    continue
                rows.append(dict(condition=cond, signal=sig, snapshot_day=int(t),
                                 mean=float(col.mean()), q1=float(np.percentile(col, 25)),
                                 q3=float(np.percentile(col, 75))))
    return pd.DataFrame(rows)


def kendall_window(runs, t_c, win=60, agreement="primary"):
    """Descriptive Kendall tau of every indicator against time in [t_c - win, t_c), ramp vs ctrl."""
    rows = []
    for sig in SIGNALS:
        for cond in ("ramp", "ctrl"):
            taus = []
            for r in runs:
                x = indicator_series(r, cond, sig, agreement) * SIGNALS[sig][2]
                m = (r["ts"] >= t_c - win) & (r["ts"] < t_c)
                taus.append(ews.kendall_trend(x[m], r["ts"][m]))
            taus = np.array(taus, float)
            rows.append(dict(signal=sig, condition=cond, kendall_tau_median=float(np.nanmedian(taus)),
                             kendall_tau_q1=float(np.nanpercentile(taus, 25)),
                             kendall_tau_q3=float(np.nanpercentile(taus, 75)),
                             frac_positive=float(np.nanmean(taus > 0))))
    return pd.DataFrame(rows)
