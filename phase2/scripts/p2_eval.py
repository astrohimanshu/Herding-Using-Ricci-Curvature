"""Part 2 evaluation: detectors, thresholds, ROC points, leads, demo-seed choice, text channel.

Reads phase2/results/part2/{delta0.5,delta2.0,text_d0.5}/ and writes CSVs next to them:
  eval_delta{Δ}.csv          full detector table (primary + active agreement, both references)
  roc_delta{Δ}.csv           per-test-seed window scores for every (signal, detector)
  leads_delta{Δ}.csv         per-test-seed first alarm and lead per detector
  tipping_delta{Δ}.csv       tip rates and tau_obs summary
  eval_text_d0.5.csv         same detector table on classifier-read stances
  demo_seeds.json            demo seeds chosen for the figures, with the rule used
  part2_eval.done
Usage: uv run python phase2/scripts/p2_eval.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import RES  # noqa: E402
from herding_ricci.phase2 import rung1_analysis as r1  # noqa: E402
from herding_ricci.phase2 import evaluate as ev  # noqa: E402
from herding_ricci.phase2 import detectors as det  # noqa: E402

P2 = RES / "part2"
T_C, T, WIN = 150, 300, 60
N_CAL = 50
CURV = ["curv_mass", "curv_kall", "curv_beta_decline", "curv_kplus"]


def cal_mask(runs):
    return np.array([r["seed"] < N_CAL for r in runs])


def window_scores(runs, mask, agreement="primary", pos_ref="tc"):
    """Per test seed: positive score (ramp, window before the reference) and negative score
    (control, last 60 days) for every signal x detector, plus first alarms and leads."""
    rows, leads = [], []
    test = [r for r, c in zip(runs, mask) if not c]
    cal = [r for r, c in zip(runs, mask) if c]
    for sig in r1.SIGNALS:
        src = r1.SIGNALS[sig][0]
        if src == "M" and agreement != "primary":
            continue
        scored = r1.score_runs(runs, sig, agreement)
        for d in r1.DETECTORS:
            sc_all = scored[d]
            sc_test = [s for s, c in zip(sc_all, mask) if not c]
            sc_cal = [s for s, c in zip(sc_all, mask) if c]
            thr = ev.calibrate_threshold([np.nanmax(np.nan_to_num(s["score_ctrl"], nan=-np.inf)) for s in sc_cal])
            for r, s in zip(test, sc_test):
                ref = r["tau_obs_ramp"] if (pos_ref == "tau_obs" and r["tau_obs_ramp"] is not None) else T_C
                rows.append(dict(seed=r["seed"], signal=sig, detector=d, agreement=agreement, positives_ref=pos_ref,
                                 score_pos=ev.window_max(r["ts"], s["score_ramp"], ref - WIN, ref),
                                 score_neg_hard=ev.window_max(r["ts"], s["score_ctrl"], T - WIN, T)))
                a = det.first_alarm(r["ts"], s["score_ramp"], thr)
                ac = det.first_alarm(r["ts"], s["score_ctrl"], thr)
                leads.append(dict(seed=r["seed"], signal=sig, detector=d, agreement=agreement, threshold=thr,
                                  first_alarm_ramp=a, first_alarm_ctrl=ac, tau_obs=r["tau_obs_ramp"],
                                  lead_tc=(T_C - a) if (a is not None and a < T_C) else np.nan,
                                  lead_tauobs=(r["tau_obs_ramp"] - a) if (a is not None and r["tau_obs_ramp"] is not None
                                                                          and a < r["tau_obs_ramp"]) else np.nan))
    return pd.DataFrame(rows), pd.DataFrame(leads)


def evaluate_delta(delta):
    cfg, runs = r1.load_ensemble(P2 / f"delta{delta}")
    mask = cal_mask(runs)
    tabs = []
    for ref in ("tc", "tau_obs"):
        df = r1.full_evaluation(runs, T_C, T, mask, agreements=("primary", "active"), pos_ref=ref)
        df.insert(0, "delta", delta)
        tabs.append(df)
    evdf = pd.concat(tabs, ignore_index=True)
    evdf.to_csv(P2 / f"eval_delta{delta}.csv", index=False)
    primary_ref = "tau_obs" if delta == 2.0 else "tc"
    roc, leads = window_scores(runs, mask, "primary", primary_ref)
    roc.to_csv(P2 / f"roc_delta{delta}.csv", index=False)
    leads.to_csv(P2 / f"leads_delta{delta}.csv", index=False)
    tip = r1.tipping_summary(runs, T_C)
    tip.update(delta=delta, J_star=cfg["J_star"], J_c_mf=cfg["J_c_mf"])
    pd.DataFrame([tip]).to_csv(P2 / f"tipping_delta{delta}.csv", index=False)
    kw = r1.kendall_window(runs, T_C)
    kw.to_csv(P2 / f"kendall_delta{delta}.csv", index=False)
    return cfg, runs, evdf, leads, tip, primary_ref


def best_curvature(evdf, ref, agreement="primary"):
    d = evdf[(evdf.positives_ref == ref) & (evdf.agreement == agreement) & evdf.signal.isin(CURV)]
    return d.sort_values("auroc_hard", ascending=False).iloc[0]


def choose_demo(runs, leads, best, seed_min=N_CAL, want_positive_M=True):
    """Test seed whose lead (best curvature detector) is closest to the median lead, with a
    'for' majority at the end (M > 0) so the comment table reads naturally."""
    L = leads[(leads.signal == best.signal) & (leads.detector == best.detector)].set_index("seed")
    cands = []
    for r in runs:
        if r["seed"] < seed_min or r["seed"] not in L.index:
            continue
        if want_positive_M and r["M_ramp"][-30:].mean() <= 0:
            continue
        ld = L.loc[r["seed"], "lead_tc"]
        if np.isfinite(ld):
            cands.append((r["seed"], ld))
    if not cands:
        return int(runs[seed_min]["seed"]), "first test seed (no seed with a lead and M > 0)"
    med = np.median([l for _, l in cands])
    seed = min(cands, key=lambda x: (abs(x[1] - med), x[0]))[0]
    return int(seed), f"test seed with M > 0 whose {best.signal}/{best.detector} lead is closest to the median ({med:.0f} d)"


def evaluate_text():
    """Runs built from the text-channel files, in the rung1_analysis layout (primary = text series)."""
    d05 = P2 / "delta0.5"; td = P2 / "text_d0.5"
    runs = []
    for f in sorted(td.glob("seed*.npz")):
        d = np.load(f); seed = int(d["seed"]); r1d = np.load(d05 / f"seed{seed:03d}.npz")
        r = dict(seed=seed, ts=d["ts"], M_ramp=r1d["M_ramp"], M_ctrl=r1d["M_ctrl"],
                 tau_obs_ramp=None if int(d["tau_obs_ramp"]) < 0 else int(d["tau_obs_ramp"]),
                 tau_obs_ctrl=None if int(d["tau_obs_ctrl"]) < 0 else int(d["tau_obs_ctrl"]))
        for cond in ("ramp", "ctrl"):
            arr = d[f"series_{cond}_text"]
            r[f"{cond}_primary"] = {c: arr[:, k] for k, c in enumerate(r1.SERIES_COLS)}
        runs.append(r)
    mask = cal_mask(runs)
    df = r1.full_evaluation(runs, T_C, T, mask, agreements=("primary",), pos_ref="tc")
    df.insert(0, "pipeline", "text (classifier-read)")
    df.to_csv(P2 / "eval_text_d0.5.csv", index=False)
    roc, leads = window_scores(runs, mask, "primary", "tc")
    roc.to_csv(P2 / "roc_text_d0.5.csv", index=False)
    leads.to_csv(P2 / "leads_text_d0.5.csv", index=False)
    acc = []
    for f in sorted(td.glob("seed*.npz")):
        d = np.load(f)
        acc.append(dict(seed=int(d["seed"]), accuracy_ramp=1 - float(d["misread_daily_ramp"].mean()),
                        accuracy_ctrl=1 - float(d["misread_daily_ctrl"].mean())))
    pd.DataFrame(acc).to_csv(P2 / "text_accuracy_per_seed.csv", index=False)
    return df


def main():
    t0 = time.time()
    demo = {}
    for delta in (0.5, 2.0):
        if not (P2 / f"delta{delta}" / "ensemble.done").exists():
            print(f"[eval] delta={delta} ensemble not finished, skipped"); continue
        cfg, runs, evdf, leads, tip, ref = evaluate_delta(delta)
        best = best_curvature(evdf, ref)
        if best.auroc_hard >= 0.6:
            seed, rule = choose_demo(runs, leads, best)
            demo_sig, demo_det = best.signal, best.detector
        else:
            # no curvature detector works here: show the Phase 1 alarm series on the seed whose
            # observed tipping day is the median one (positive majority for readability)
            cands = [(r["seed"], r["tau_obs_ramp"]) for r in runs if r["seed"] >= N_CAL and r["tau_obs_ramp"] is not None
                     and r["M_ramp"][-30:].mean() > 0]
            med = np.median([t for _, t in cands])
            seed = int(min(cands, key=lambda x: (abs(x[1] - med), x[0]))[0])
            rule = f"no curvature detector reaches AUROC 0.6; test seed with M > 0 whose tau_obs is closest to the median ({med:.0f} d), showing the Phase 1 alarm series m+"
            demo_sig, demo_det = "curv_mass", "cusum"
        demo[str(delta)] = dict(seed=seed, rule=rule, best_signal=best.signal, best_detector=best.detector,
                                best_auroc=float(best.auroc_hard), positives_ref=ref, demo_signal=demo_sig, demo_detector=demo_det)
        print(f"[eval] delta={delta}: tip {tip['ramp_tip_rate']:.2f}/{tip['ctrl_tip_rate']:.2f}, best {best.signal}/{best.detector} "
              f"AUROC {best.auroc_hard:.3f}, demo seed {seed} ({rule})  {time.time()-t0:.0f}s", flush=True)
    if (P2 / "text_d0.5" / "render.done").exists():
        df = evaluate_text()
        b = df[df.signal.isin(CURV)].sort_values("auroc_hard", ascending=False).iloc[0]
        print(f"[eval] text channel: best {b.signal}/{b.detector} AUROC {b.auroc_hard:.3f}")
    else:
        print("[eval] text channel not rendered yet, skipped")
    (P2 / "demo_seeds.json").write_text(json.dumps(demo, indent=2))
    (P2 / "part2_eval.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"[eval] done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
