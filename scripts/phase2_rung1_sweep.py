"""Rung 1 sweeps: locate the real critical coupling J_c* on the follow graph.

Writes results/phase2_rung1/sweeps/*.csv (+ config JSON) and a .done marker:
  chi_er_delta{Δ}.csv            susceptibility vs constant J on the ER graph (25 J x seeds)
  chi_complete_delta{Δ}.csv      complete graph at N in {66, 264, 1056}
  hysteresis_delta2.0.csv        up- and down-ramp |M| vs J at Δ = 2.0
  chance_agreement.csv           empirical vs theoretical chance agreement at J = 0
  jc_star.json                   J_c* per Δ and the graph shift factor s_G

Usage: uv run python scripts/phase2_rung1_sweep.py [--n-seeds 20] [--jobs 12]
"""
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

OUT = ROOT / "results" / "phase2_rung1" / "sweeps"
GRAPH_SEED = 1000
N = 66
DELTAS = [0.5, 2.0]


def one_chi(A, delta, J, seed, burn_in, T, h_sd):
    rng = np.random.default_rng([seed, 7])
    h = rng.normal(0.0, h_sd, A.shape[0])
    st = ss.simulate_stances(A, np.full(T, J), delta, h, seed, burn_in=burn_in)
    M = ss.order_parameter(st)
    return dict(delta=delta, J=J, seed=seed, chi=ss.susceptibility(st),
                mean_absM=float(np.abs(M).mean()), var_M=float(M.var()))


def chi_peak(df):
    """J at the seed-averaged χ peak, refined by a local quadratic fit over 5 points."""
    g = df.groupby("J")["chi"].mean()
    J = g.index.values
    c = g.values
    k = int(np.argmax(c))
    lo, hi = max(0, k - 2), min(len(J), k + 3)
    if hi - lo >= 3:
        a, b, _ = np.polyfit(J[lo:hi], c[lo:hi], 2)
        if a < 0:
            jpk = -b / (2 * a)
            if J[lo] <= jpk <= J[hi - 1]:
                return float(jpk), float(J[k])
    return float(J[k]), float(J[k])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=20)
    ap.add_argument("--n-points", type=int, default=25)
    ap.add_argument("--burn-in", type=int, default=500)
    ap.add_argument("--T", type=int, default=2000)
    ap.add_argument("--h-sd", type=float, default=0.1)
    ap.add_argument("--jobs", type=int, default=12)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cfg = vars(a) | dict(N=N, graph_seed=GRAPH_SEED, deltas=DELTAS, mean_degree=10.0)
    (OUT / "config.json").write_text(json.dumps(cfg, indent=2))

    A_er = ss.make_er_graph(N, 10.0, GRAPH_SEED)
    np.save(OUT / "er_graph.npy", A_er)
    jc_out = {}
    par = Parallel(n_jobs=a.jobs)

    # ---- ER susceptibility sweeps ----
    for delta in DELTAS:
        f = OUT / f"chi_er_delta{delta}.csv"
        if not f.exists():
            Jmf = ss.jc_mean_field(delta)
            Js = np.linspace(0.5 * Jmf, 1.5 * Jmf, a.n_points)
            rows = par(delayed(one_chi)(A_er, delta, J, s, a.burn_in, a.T, a.h_sd)
                       for J in Js for s in range(a.n_seeds))
            pd.DataFrame(rows).to_csv(f, index=False)
            print(f"[sweep] ER delta={delta} done {time.time()-t0:.0f}s", flush=True)
        df = pd.read_csv(f)
        jstar, jgrid = chi_peak(df)
        Jmf = ss.jc_mean_field(delta)
        jc_out[str(delta)] = dict(J_c_mf=Jmf, J_c_star=jstar, J_c_star_grid=jgrid,
                                  s_G=jstar / Jmf)

    # ---- complete-graph convergence check (fewer seeds for the big systems) ----
    for delta in DELTAS:
        f = OUT / f"chi_complete_delta{delta}.csv"
        if f.exists():
            continue
        Jmf = ss.jc_mean_field(delta)
        Js = np.linspace(0.7 * Jmf, 1.3 * Jmf, a.n_points)
        rows = []
        for n, nseeds in [(66, a.n_seeds), (264, max(4, a.n_seeds // 2)), (1056, max(2, a.n_seeds // 5))]:
            A = ss.make_complete_graph(n)
            r = par(delayed(one_chi)(A, delta, J, s, a.burn_in, a.T, 0.0)
                    for J in Js for s in range(nseeds))
            for d in r:
                d["N"] = n
            rows += r
            print(f"[sweep] complete delta={delta} N={n} done {time.time()-t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(f, index=False)

    # ---- hysteresis at Δ = 2.0 ----
    f = OUT / "hysteresis_delta2.0.csv"
    if not f.exists():
        delta = 2.0
        Jmf = ss.jc_mean_field(delta)
        nsteps, hold = 60, 60
        Jgrid = np.linspace(0.6 * Jmf, 1.4 * Jmf, nsteps)
        rows = []
        for seed in range(6):
            rng = np.random.default_rng([seed, 11])
            h = rng.normal(0.0, a.h_sd, N)
            up = np.repeat(Jgrid, hold)
            st_up = ss.simulate_stances(A_er, up, delta, h, seed, burn_in=300)
            s_last = st_up[-1]
            down = np.repeat(Jgrid[::-1], hold)
            st_dn = ss.simulate_stances(A_er, down, delta, h, seed + 500, burn_in=0, s0=s_last)
            Mu = ss.order_parameter(st_up).reshape(nsteps, hold)[:, hold // 2:].mean(1)
            Md = ss.order_parameter(st_dn).reshape(nsteps, hold)[:, hold // 2:].mean(1)
            for J, mu, md in zip(Jgrid, np.abs(Mu), np.abs(Md)[::-1]):
                rows.append(dict(seed=seed, J=J, absM_up=mu, absM_down=md))
        pd.DataFrame(rows).to_csv(f, index=False)
        print(f"[sweep] hysteresis done {time.time()-t0:.0f}s", flush=True)

    # ---- chance agreement at J = 0 ----
    f = OUT / "chance_agreement.csv"
    if not f.exists():
        rows = []
        for delta in DELTAS:
            th, p = ss.chance_agreement(delta)
            th_act = ss.chance_active_agreement(delta)
            st = ss.simulate_stances(A_er, np.zeros(2000), delta, np.zeros(N), 3, burn_in=100)
            same = np.zeros(0)
            emp = 0.0
            emp_act = 0.0
            cnt = 0
            for t in range(0, 2000, 10):
                s = st[t]
                eq = (s[:, None] == s[None, :])
                act = eq & (s[:, None] != 0)
                iu = np.triu_indices(N, 1)
                emp += eq[iu].mean()
                emp_act += act[iu].mean()
                cnt += 1
            rows.append(dict(delta=delta, P_minus=p[0], P_0=p[1], P_plus=p[2],
                             chance_theory=th, chance_empirical=emp / cnt,
                             chance_active_theory=th_act, chance_active_empirical=emp_act / cnt))
        pd.DataFrame(rows).to_csv(f, index=False)

    (OUT / "jc_star.json").write_text(json.dumps(jc_out, indent=2))
    (OUT / "sweeps.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    print(json.dumps(jc_out, indent=2))
    print(f"[sweep] all done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
