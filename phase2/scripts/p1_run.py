"""Part 1 runs: GeomHerd on the reduced CWS market (Phase 1 re-run under the phase2 conventions).

Writes phase2/results/part1/
  runs/<label>.npz (+ .done)   one file per simulated trajectory
  classes.json                 which children are demo / positives / calibration / test controls
  eval_detectors.csv           detector scorecard (test seeds only)
  eval_per_run.csv             per-run first alarm / lead per detector
  cck_gamma3.csv               augmented CCK regression per seed (HAC s.e.)
  part1.done

Usage: uv run python phase2/scripts/p1_run.py [--jobs 20]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm_api
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import RES, ROOT  # noqa: E402
import cws_sim as cws  # noqa: E402
from herding_ricci import pipeline as pl  # noqa: E402
from herding_ricci.phase2 import detectors as det  # noqa: E402
from herding_ricci.phase2 import evaluate as ev  # noqa: E402

OUT = RES / "part1"
RUNS = OUT / "runs"
TW, DT, W0 = pl.TW, pl.DT, pl.W0
WIN_SNAPS = 60                      # scoring window: 60 snapshots = 600 steps
POS_CHILDREN = [c for c in range(1, 49)]      # ramp schedule (b); child 4 = demo
CTRL_CHILDREN = list(range(64, 124))            # kappa = 0.5, 60 new children
N_POS_TARGET = 30
TAU_MIN = 300

# signal -> (column, sign, sd floor, label)
SIGNALS = {
    "curv_mass": ("mass", +1, 0.005, "positive-curvature mass m+ (Phase 1 alarm series)"),
    "curv_kall": ("kall", +1, 0.005, "mean curvature over all edges"),
    "curv_beta_decline": ("beta", -1, 0.01, "decline of the bridge fraction beta-"),
    "curv_kplus": ("kplus", +1, 0.005, "strict mean kappa over E+"),
    "graph_nedge": ("nedge", +1, 5.0, "edge count (density caveat)"),
}
DETECTORS = ["zscore", "cusum"]


def run_one(label, child_idx, schedule_name):
    f = RUNS / f"{label}.npz"
    if (RUNS / f"{label}.done").exists():
        return label, 0.0
    t0 = time.time()
    sched = cws.KAPPA_B if schedule_name == "ramp" else cws.kappa_const(
        cws.KAPPA_SUB if schedule_name == "sub" else cws.KAPPA_SUPER)
    sim = cws.simulate(sched, cws.children()[child_idx])
    ts, S = pl.curvature_series(sim["actions"], tw=TW, dt=DT, w0=W0)
    tau = cws.tau_star(sim["Va"])
    csad, Rm = cws.csad_series(sim["rets"])
    np.savez_compressed(
        f, child=child_idx, schedule=schedule_name, kappa=sched,
        actions=sim["actions"], prices=sim["prices"], rets=sim["rets"], Va=sim["Va"],
        Va_smooth=cws.smooth_causal(sim["Va"]), n_flipped=sim["n_flipped"],
        csad=csad, Rm=Rm, ts=ts,
        series=np.column_stack([S["nedge"], S["mass"], S["kplus"], S["beta"], S["kall"]]),
        tau_star=-1 if tau is None else tau,
        n_crossings=cws.up_crossings(cws.smooth_causal(sim["Va"]), cws.THETA_EVENT),
        price_peak=sim["prices"].max())
    (RUNS / f"{label}.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    return label, time.time() - t0


def load(label):
    d = np.load(RUNS / f"{label}.npz")
    r = {k: d[k] for k in d.files}
    r["tau_star"] = None if int(d["tau_star"]) < 0 else int(d["tau_star"])
    r["S"] = {c: r["series"][:, k] for k, c in enumerate(["nedge", "mass", "kplus", "beta", "kall"])}
    return r


def gamma3(r):
    """Augmented CCK regression CSAD_t = g0 + g1|R_m| + g2 R_m^2 + g3 kappa_bar + e on the snapshot grid."""
    ts = r["ts"]
    cs = np.array([r["csad"][t - DT:t].mean() for t in ts])
    rm = np.array([r["Rm"][t - DT:t].mean() for t in ts])
    X = np.column_stack([np.ones(len(cs)), np.abs(rm), rm ** 2, r["S"]["kall"]])
    res = sm_api.OLS(cs, X).fit(cov_type="HAC", cov_kwds={"maxlags": 10})
    return float(res.params[3]), float(res.bse[3]), float(res.pvalues[3])


def score(r, signal):
    col, sign, floor, _ = SIGNALS[signal]
    return det.scores_for(sign * r["S"][col], sd_floor=floor)


def evaluate(pos, cal, test, T=cws.T_STEPS, fa_rate=0.10):
    rows, per_run = [], []
    W = WIN_SNAPS * DT
    for sig in SIGNALS:
        sp = [score(r, sig) for r in pos]
        sc = [score(r, sig) for r in cal]
        st = [score(r, sig) for r in test]
        for d in DETECTORS:
            thr = ev.calibrate_threshold([np.nanmax(np.nan_to_num(s[d], nan=-np.inf)) for s in sc], fa_rate)
            p_scores = [ev.window_max(r["ts"], s[d], r["tau_star"] - W, r["tau_star"]) for r, s in zip(pos, sp)]
            n_scores = [ev.window_max(r["ts"], s[d], T - W, T) for r, s in zip(test, st)]
            au = ev.auroc(p_scores, n_scores)
            lo, hi = ev.auroc_ci(p_scores, n_scores)
            alarms = [det.first_alarm(r["ts"], s[d], thr) for r, s in zip(pos, sp)]
            in_win = [a is not None and r["tau_star"] - W <= a < r["tau_star"] for a, r in zip(alarms, pos)]
            before = [a is not None and a < r["tau_star"] for a, r in zip(alarms, pos)]
            early = [a is not None and a < r["tau_star"] - W for a, r in zip(alarms, pos)]
            leads = np.array([r["tau_star"] - a for a, r in zip(alarms, pos) if a is not None and a < r["tau_star"]], float)
            fa = [det.first_alarm(r["ts"], s[d], thr) is not None for r, s in zip(test, st)]
            rows.append(dict(signal=sig, detector=d, description=SIGNALS[sig][3], threshold=thr,
                             n_pos=len(pos), n_cal_ctrl=len(cal), n_test_ctrl=len(test),
                             recall_window=float(np.mean(in_win)), alarm_before_event=float(np.mean(before)),
                             early_alarm_rate=float(np.mean(early)), fa_rate_test_controls=float(np.mean(fa)),
                             auroc_hard=au, auroc_lo=lo, auroc_hi=hi,
                             lead_median=float(np.median(leads)) if len(leads) else np.nan,
                             lead_q1=float(np.percentile(leads, 25)) if len(leads) else np.nan,
                             lead_q3=float(np.percentile(leads, 75)) if len(leads) else np.nan,
                             n_leads=int(len(leads))))
            for r, a in zip(pos, alarms):
                per_run.append(dict(signal=sig, detector=d, child=int(r["child"]), tau_star=r["tau_star"],
                                    first_alarm=a, lead=(r["tau_star"] - a) if a is not None else np.nan))
    # Phase 1 plain threshold on m+ (theta_geom = 0.30), fixed, not calibrated
    thr = 0.30
    alarms = [pl.first_cross(r["ts"], r["S"]["mass"], thr) for r in pos]
    leads = np.array([r["tau_star"] - a for a, r in zip(alarms, pos) if a is not None and a < r["tau_star"]], float)
    p_scores = [ev.window_max(r["ts"], r["S"]["mass"], r["tau_star"] - W, r["tau_star"]) for r in pos]
    n_scores = [ev.window_max(r["ts"], r["S"]["mass"], T - W, T) for r in test]
    lo, hi = ev.auroc_ci(p_scores, n_scores)
    rows.append(dict(signal="curv_mass", detector="phase1_threshold_0.30", description="Phase 1 plain threshold m+ > 0.30 (fixed)",
                     threshold=thr, n_pos=len(pos), n_cal_ctrl=0, n_test_ctrl=len(test),
                     recall_window=float(np.mean([a is not None and r["tau_star"] - W <= a < r["tau_star"] for a, r in zip(alarms, pos)])),
                     alarm_before_event=float(np.mean([a is not None and a < r["tau_star"] for a, r in zip(alarms, pos)])),
                     early_alarm_rate=float(np.mean([a is not None and a < r["tau_star"] - W for a, r in zip(alarms, pos)])),
                     fa_rate_test_controls=float(np.mean([pl.first_cross(r["ts"], r["S"]["mass"], thr) is not None for r in test])),
                     auroc_hard=ev.auroc(p_scores, n_scores), auroc_lo=lo, auroc_hi=hi,
                     lead_median=float(np.median(leads)) if len(leads) else np.nan,
                     lead_q1=float(np.percentile(leads, 25)) if len(leads) else np.nan,
                     lead_q3=float(np.percentile(leads, 75)) if len(leads) else np.nan, n_leads=int(len(leads))))
    for r, a in zip(pos, alarms):
        per_run.append(dict(signal="curv_mass", detector="phase1_threshold_0.30", child=int(r["child"]),
                            tau_star=r["tau_star"], first_alarm=a, lead=(r["tau_star"] - a) if a is not None else np.nan))
    return pd.DataFrame(rows), pd.DataFrame(per_run)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=20)
    a = ap.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    jobs = [(f"ramp_c{c:03d}", c, "ramp") for c in POS_CHILDREN]
    jobs += [(f"sub_c{c:03d}", c, "sub") for c in [0] + CTRL_CHILDREN]
    jobs += [(f"super_c{c:03d}", c, "super") for c in cws.C_CHILDREN]
    res = Parallel(n_jobs=a.jobs)(delayed(run_one)(*j) for j in jobs)
    times = [t for _, t in res if t > 0]
    print(f"[part1] {len(jobs)} runs, new={len(times)}, mean {np.mean(times) if times else 0:.1f}s, "
          f"wall {time.time()-t0:.0f}s", flush=True)

    # ---- classes ----
    ramp = {c: load(f"ramp_c{c:03d}") for c in POS_CHILDREN}
    scan = pd.DataFrame([dict(child=c, tau_star=r["tau_star"], n_crossings=int(r["n_crossings"]),
                              max_Va=float(r["Va"].max()), price_peak=float(r["price_peak"]),
                              eligible=(r["tau_star"] is not None and r["tau_star"] >= TAU_MIN and c != cws.DEMO_CHILD))
                         for c, r in ramp.items()])
    pos_children = scan.loc[scan.eligible, "child"].tolist()[:N_POS_TARGET]
    scan["used_as_positive"] = scan.child.isin(pos_children)
    scan.to_csv(OUT / "positives_scan.csv", index=False)
    cal_children, test_children = CTRL_CHILDREN[:30], CTRL_CHILDREN[30:]
    classes = dict(demo_child=cws.DEMO_CHILD, subcritical_demo_child=0, positives=pos_children,
                   controls_calibration=cal_children, controls_test=test_children,
                   cck_phase1_children=cws.C_CHILDREN, tw=TW, dt=DT, w0=W0, win_snapshots=WIN_SNAPS,
                   tau_min=TAU_MIN, T=cws.T_STEPS, schedule_positives="Phase 1 ramp (b): 0.5 -> 1.02 over [430,470], 1.02 -> 1.8 over [900,1100]",
                   schedule_controls="constant kappa = 0.5")
    (OUT / "classes.json").write_text(json.dumps(classes, indent=2))
    print(f"[part1] positives {len(pos_children)} of {int(scan.eligible.sum())} eligible ramp children; "
          f"controls {len(cal_children)} cal + {len(test_children)} test", flush=True)

    # ---- detector evaluation ----
    pos = [ramp[c] for c in pos_children]
    cal = [load(f"sub_c{c:03d}") for c in cal_children]
    test = [load(f"sub_c{c:03d}") for c in test_children]
    ctrl_tips = [r["tau_star"] is not None for r in cal + test]
    ev_df, per_run = evaluate(pos, cal, test)
    ev_df.to_csv(OUT / "eval_detectors.csv", index=False)
    per_run.to_csv(OUT / "eval_per_run.csv", index=False)
    print(ev_df[["signal", "detector", "recall_window", "fa_rate_test_controls", "auroc_hard", "lead_median"]].to_string())
    print(f"[part1] controls that ever cross the event threshold: {sum(ctrl_tips)}/{len(ctrl_tips)}")

    # ---- CCK regression ----
    rows = []
    for c in pos_children:
        g, se, p = gamma3(ramp[c])
        rows.append(dict(protocol="ramp positives (this run)", child=c, tau_star=ramp[c]["tau_star"], gamma3=g, HAC_se=se, p_value=p))
    for c in cws.C_CHILDREN:
        r = load(f"super_c{c:03d}")
        g, se, p = gamma3(r)
        rows.append(dict(protocol="Phase 1 protocol (constant kappa = 1.8)", child=c, tau_star=r["tau_star"], gamma3=g, HAC_se=se, p_value=p))
    cck = pd.DataFrame(rows)
    cck.to_csv(OUT / "cck_gamma3.csv", index=False)
    for prot, g in cck.groupby("protocol"):
        print(f"[cck] {prot}: median gamma3 {g.gamma3.median():.5f}, negative {int((g.gamma3 < 0).sum())}/{len(g)}")
    (OUT / "part1.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"[part1] done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
