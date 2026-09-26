"""Rung 2 analysis: the four pipelines on identical seeds.

(i) true stances (Rung 1 primary series), (ii) classifier-read text, (iii) de-biased
agreement, (iv) matched synthetic noise. Detector scoring and evaluation reuse the Rung 1
machinery; only the source of the per-snapshot series differs."""

from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import detectors as det
from . import evaluate as ev
from .rung1_analysis import SERIES_COLS, SIGNALS, DETECTORS

PIPELINES = {"true": "(i) true stances", "text": "(ii) LLM text, classifier-read",
             "debiased": "(iii) LLM text, de-biased agreement", "synthetic": "(iv) matched synthetic noise"}
CURV_SIGNALS = ["curv_mass", "curv_kall", "curv_beta_decline", "graph_nedge"]


def load_rung2(res_dir, rung1_dir):
    res_dir, rung1_dir = Path(res_dir), Path(rung1_dir)
    cfg = json.loads((res_dir / "config.json").read_text())
    runs = []
    for f in sorted(glob.glob(str(res_dir / "seed*.npz"))):
        d = np.load(f)
        seed = int(d["seed"])
        r1 = np.load(rung1_dir / f"seed{seed:03d}.npz")
        r = dict(seed=seed, ts=d["ts"], agent_styles=d["agent_styles"],
                 tau_obs_ramp=None if int(d["tau_obs_ramp"]) < 0 else int(d["tau_obs_ramp"]),
                 tau_obs_ctrl=None if int(d["tau_obs_ctrl"]) < 0 else int(d["tau_obs_ctrl"]),
                 M_ramp=r1["M_ramp"], M_ctrl=r1["M_ctrl"])
        for cond in ("ramp", "ctrl"):
            r[f"{cond}_true"] = {c: r1[f"series_{cond}_primary"][:, k] for k, c in enumerate(SERIES_COLS)}
            for p in ("text", "debiased", "synthetic"):
                arr = d[f"series_{cond}_{p}"]
                r[f"{cond}_{p}"] = {c: arr[:, k] for k, c in enumerate(SERIES_COLS)}
            r[f"misread_{cond}"] = d[f"misread_daily_{cond}"]
            r[f"misread_syn_{cond}"] = d[f"misread_daily_syn_{cond}"]
            r[f"shat_{cond}"] = d[f"shat_{cond}"]
            r[f"stances_{cond}"] = r1[f"stances_{cond}"]
        runs.append(r)
    return cfg, runs


def indicator(run, cond, pipeline, signal):
    src, col, sign, _, _ = SIGNALS[signal]
    return sign * np.asarray(run[f"{cond}_{pipeline}"][col], float)


def score_runs(runs, pipeline, signal):
    out = {d: [] for d in DETECTORS}
    floor = SIGNALS[signal][4]
    for r in runs:
        sr = det.scores_for(indicator(r, "ramp", pipeline, signal), sd_floor=floor)
        sc = det.scores_for(indicator(r, "ctrl", pipeline, signal), sd_floor=floor)
        for d in DETECTORS:
            out[d].append(dict(ts=r["ts"], score_ramp=sr[d], score_ctrl=sc[d], tau_obs_ramp=r["tau_obs_ramp"]))
    return out


def full_evaluation(runs, t_c, T, cal_mask, fa_rate=0.10):
    rows = []
    for p in PIPELINES:
        for sig in CURV_SIGNALS:
            scored = score_runs(runs, p, sig)
            for d in DETECTORS:
                row = ev.evaluate_detector(scored[d], d, t_c, T, cal_mask, fa_rate=fa_rate)
                row.update(pipeline=p, pipeline_label=PIPELINES[p], signal=sig)
                rows.append(row)
    df = pd.DataFrame(rows)
    front = ["pipeline", "pipeline_label", "signal", "detector"]
    return df[front + [c for c in df.columns if c not in front]]


def accuracy_and_overdispersion(runs):
    """Per-run accuracy of the read-back stances and the day-level error overdispersion
    (variance of the daily misread fraction / binomial variance), text vs synthetic."""
    rows = []
    for r in runs:
        N = r["shat_ramp"].shape[1]
        for cond in ("ramp", "ctrl"):
            f = r[f"misread_{cond}"]; g = r[f"misread_syn_{cond}"]
            p = f.mean(); q = g.mean()
            rows.append(dict(seed=r["seed"], condition=cond, accuracy_text=1 - p, accuracy_synthetic=1 - q,
                             overdispersion_text=float(f.var(ddof=1) / max(p * (1 - p) / N, 1e-12)),
                             overdispersion_synthetic=float(g.var(ddof=1) / max(q * (1 - q) / N, 1e-12))))
    return pd.DataFrame(rows)
