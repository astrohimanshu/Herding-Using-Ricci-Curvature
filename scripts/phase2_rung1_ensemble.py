"""Rung 1 ensemble: ramp vs control runs, curvature pipeline, critical-slowing-down baselines.

For each seed writes results/phase2_rung1/delta{Δ}/seed{sss}.npz (+ .done):
  stances_ramp, stances_ctrl        (T, N) int8
  M_ramp, M_ctrl                    (T,)
  ts                                snapshot days
  series_{ramp,ctrl}_{primary,active}  (n_snap, 5) columns nedge, mass, kplus, beta, kall
  tau_obs_ramp, tau_obs_ctrl        (-1 if never)
  h                                 private leans
Resumable: seeds with a .done marker are skipped.

Usage: uv run python scripts/phase2_rung1_ensemble.py --delta 0.5 --n-seeds 100 --jobs 12
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from herding_ricci import pipeline as pl  # noqa: E402
from herding_ricci.phase2 import social_sim as ss  # noqa: E402

RES = ROOT / "results" / "phase2_rung1"
N = 66
T = 300
BURN = 200
TW, DT = 20, 3           # agreement window (days), snapshot cadence (days)
W0 = 0.5


def run_seed(seed, delta, J_star, A, out_dir, h_sd):
    f = out_dir / f"seed{seed:03d}.npz"
    done = out_dir / f"seed{seed:03d}.done"
    if done.exists():
        return seed, 0.0
    t0 = time.time()
    rng = np.random.default_rng([seed, 101])
    h = rng.normal(0.0, h_sd, N)
    payload = dict(h=h, delta=delta, J_star=J_star, seed=seed)
    for cond, sched in [("ramp", ss.ramp_schedule(J_star, T)), ("ctrl", ss.control_schedule(J_star, T))]:
        st = ss.simulate_stances(A, sched, delta, h, seed * 2 + (cond == "ctrl"), burn_in=BURN)
        M = ss.order_parameter(st)
        to = ss.tau_obs(M)
        payload[f"stances_{cond}"] = st
        payload[f"M_{cond}"] = M
        payload[f"tau_obs_{cond}"] = -1 if to is None else to
        payload[f"J_{cond}"] = sched
        for tag, active in [("primary", False), ("active", True)]:
            ts, S = pl.curvature_series(st, tw=TW, dt=DT, w0=W0, active_only=active)
            payload["ts"] = ts
            payload[f"series_{cond}_{tag}"] = np.column_stack(
                [S["nedge"], S["mass"], S["kplus"], S["beta"], S["kall"]])
    np.savez_compressed(f, **payload)
    done.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    return seed, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delta", type=float, required=True)
    ap.add_argument("--n-seeds", type=int, default=100)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--h-sd", type=float, default=0.1)
    ap.add_argument("--jc-json", default=str(RES / "sweeps" / "jc_star.json"))
    ap.add_argument("--graph", default=str(RES / "sweeps" / "er_graph.npy"))
    a = ap.parse_args()
    jc = json.loads(Path(a.jc_json).read_text())[str(a.delta)]
    J_star = jc["J_c_star"]
    A = np.load(a.graph)
    out_dir = RES / f"delta{a.delta}"
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = vars(a) | dict(N=N, T=T, burn_in=BURN, tw=TW, dt=DT, w0=W0, J_star=J_star,
                         t_c=ss.ramp_tc(T), graph_seed=1000)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    t0 = time.time()
    seeds = range(a.seed_start, a.seed_start + a.n_seeds)
    res = Parallel(n_jobs=a.jobs, verbose=0)(
        delayed(run_seed)(s, a.delta, J_star, A, out_dir, a.h_sd) for s in seeds)
    times = [t for _, t in res if t > 0]
    print(f"[ensemble] delta={a.delta} seeds={a.n_seeds} new={len(times)} "
          f"mean {np.mean(times) if times else 0:.1f}s/seed  wall {time.time()-t0:.0f}s")
    (out_dir / "ensemble.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


if __name__ == "__main__":
    main()
