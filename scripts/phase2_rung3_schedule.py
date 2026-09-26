"""Rung 3: turn the calibrated response functions into a predicted tipping day (main env).

1. read probe_fit.json (h, J, Δ per level) -> ρ_level = J / J_c^MF(Δ_level)
2. quick Rung 1 susceptibility sweep on the same ER graph at Δ_eff -> J_c*(Δ_eff), s_G
3. low = most subcritical level, high = most supercritical; p* = (s_G - ρ_low)/(ρ_high - ρ_low)
4. ramp p(t) = p*(0.6 + 0.8 t/T) clipped to [0,1]; predicted t_c = day p(t) reaches p*

Writes results/phase2_rung3/schedule.json and sweep_delta_eff.csv."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from herding_ricci.phase2 import social_sim as ss  # noqa: E402

R3 = ROOT / "results" / "phase2_rung3"


def one_chi(A, delta, J, seed, burn_in, T):
    h = np.random.default_rng([seed, 7]).normal(0.0, 0.1, A.shape[0])
    st = ss.simulate_stances(A, np.full(T, J), delta, h, seed, burn_in=burn_in)
    return dict(J=J, seed=seed, chi=ss.susceptibility(st), mean_absM=float(np.abs(ss.order_parameter(st)).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=150)
    ap.add_argument("--n-seeds", type=int, default=12)
    ap.add_argument("--jobs", type=int, default=10)
    a = ap.parse_args()
    fit = json.loads((R3 / "probe_fit.json").read_text())["fits"]
    levels = {k: dict(h=v["h"], J=v["J"], delta=v["delta"], rho=v["rho"]) for k, v in fit.items()}
    delta_eff = float(np.mean([v["delta"] for v in levels.values()]))
    A = np.load(ROOT / "results" / "phase2_rung1" / "sweeps" / "er_graph.npy")
    Jmf = ss.jc_mean_field(delta_eff)
    Js = np.linspace(0.6 * Jmf, 1.6 * Jmf, 21)
    t0 = time.time()
    rows = Parallel(n_jobs=a.jobs)(delayed(one_chi)(A, delta_eff, J, s, 400, 1500) for J in Js for s in range(a.n_seeds))
    df = pd.DataFrame(rows); df.to_csv(R3 / "sweep_delta_eff.csv", index=False)
    g = df.groupby("J")["chi"].mean(); k = int(np.argmax(g.values)); Jg = g.index.values
    lo, hi = max(0, k - 2), min(len(Jg), k + 3)
    aa, bb, _ = np.polyfit(Jg[lo:hi], g.values[lo:hi], 2)
    jstar = float(-bb / (2 * aa)) if aa < 0 and Jg[lo] <= -bb / (2 * aa) <= Jg[hi - 1] else float(Jg[k])
    s_G = jstar / Jmf
    rho = {k: v["rho"] for k, v in levels.items()}
    low = min(rho, key=rho.get); high = max(rho, key=rho.get)
    p_star = ss.jc_mean_field(0) * 0 + (s_G - rho[low]) / (rho[high] - rho[low]) if rho[high] != rho[low] else float("inf")
    t = np.arange(a.T)
    p_ramp = np.clip(p_star * (0.6 + 0.8 * t / a.T), 0, 1)
    p_ctrl = np.clip(p_star * (0.1 + 0.8 * t / a.T), 0, 1)
    if 0 < p_star <= 1:
        t_c = float((1 - 0.6) / 0.8 * a.T)          # 75 for T = 150
        regime = "ramp crosses criticality at t_c"
    elif p_star > 1:
        t_c = None; regime = "even p = 1 (all agents at the high level) stays subcritical: ramp is a negative control"
    else:
        t_c = None; regime = "p* <= 0: even the low level is supercritical (the LLM herds regardless)"
    crossing = None
    if p_star > 0:
        idx = np.nonzero(p_ramp >= min(p_star, 1.0))[0]
        crossing = int(idx[0]) if len(idx) else None
    out = dict(levels=levels, delta_eff=delta_eff, J_c_mf_delta_eff=Jmf, J_c_star_delta_eff=jstar, s_G=s_G, rho=rho,
               low=low, high=high, p_star=float(p_star), T=a.T, predicted_t_c=t_c, ramp_crossing_day=crossing,
               regime=regime, p_ramp_start=float(p_ramp[0]), p_ramp_end=float(p_ramp[-1]), p_ctrl_end=float(p_ctrl[-1]),
               sweep_seconds=time.time() - t0, written=time.strftime("%Y-%m-%d %H:%M:%S"))
    (R3 / "schedule.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
