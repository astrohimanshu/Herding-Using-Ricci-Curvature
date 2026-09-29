"""Part 2 runs: the social-stance crowd (sweeps, ensembles, text channel).

Reuses the 2026-09-27 modules by import (herding_ricci.phase2.*, scripts/phase2_rung1_*.py) and
writes everything under phase2/results/part2/:
  sweeps/            J_c* per Δ, complete-graph convergence, hysteresis, chance agreement
  delta0.5/, delta2.0/   per-seed ramp + control runs with the curvature series (+ .done)
  text_d0.5/         Δ = 0.5 seeds rendered through the comment bank and read by the classifier
  part2_<stage>.done markers

Usage: uv run python phase2/scripts/p2_run.py --stage {sweeps,ensemble,text,all} [--jobs 20]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import RES, ROOT  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts"))
import phase2_rung1_sweep as sweep_mod  # noqa: E402
import phase2_rung1_ensemble as ens_mod  # noqa: E402
from herding_ricci import pipeline as pl  # noqa: E402
from herding_ricci.phase2 import text_channel as tc  # noqa: E402

OUT = RES / "part2"
SWEEPS = OUT / "sweeps"
BANK = ROOT / "results" / "phase2_rung2" / "bank_main_read.parquet"
TW, DT, W0 = 20, 3, 0.5
STYLE_MIX = [0.5, 0.3, 0.2]


def stage_sweeps(jobs):
    if (SWEEPS / "sweeps.done").exists():
        return
    SWEEPS.mkdir(parents=True, exist_ok=True)
    sweep_mod.OUT = SWEEPS
    sys.argv = ["phase2_rung1_sweep.py", "--n-seeds", "20", "--jobs", str(jobs)]
    sweep_mod.main()


def stage_ensemble(delta, n_seeds, jobs):
    out_dir = OUT / f"delta{delta}"
    if (out_dir / "ensemble.done").exists():
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    jc = json.loads((SWEEPS / "jc_star.json").read_text())[str(delta)]
    A = np.load(SWEEPS / "er_graph.npy")
    cfg = dict(delta=delta, n_seeds=n_seeds, N=ens_mod.N, T=ens_mod.T, burn_in=ens_mod.BURN, tw=ens_mod.TW,
               dt=ens_mod.DT, w0=ens_mod.W0, J_star=jc["J_c_star"], J_c_mf=jc["J_c_mf"], t_c=150.0,
               graph_seed=sweep_mod.GRAPH_SEED, h_sd=0.1, seed_rng="[seed, 101]")
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))
    t0 = time.time()
    res = Parallel(n_jobs=jobs)(delayed(ens_mod.run_seed)(s, delta, jc["J_c_star"], A, out_dir, 0.1)
                                for s in range(n_seeds))
    times = [t for _, t in res if t > 0]
    print(f"[ensemble] delta={delta} new={len(times)} mean {np.mean(times) if times else 0:.1f}s wall {time.time()-t0:.0f}s", flush=True)
    (out_dir / "ensemble.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


class IndexedBank(tc.CommentBank):
    """CommentBank that also returns the bank row index of every drawn comment."""

    def __init__(self, df):
        super().__init__(df)
        self.rows = {}
        for (st, s, e), g in df.groupby(["style", "stance", "event"]):
            self.rows[(st, int(s), int(e))] = g.index.to_numpy()

    def render_indexed(self, stances, agent_styles, rng):
        T, N = stances.shape
        out = np.empty((T, N), dtype=np.int8)
        idx = np.empty((T, N), dtype=np.int32)
        for t in range(T):
            e = t % len(tc.EVENTS)
            for i in range(N):
                key = (agent_styles[i], int(stances[t, i]), e)
                k = rng.integers(len(self.cells[key]))
                out[t, i] = self.cells[key][k]
                idx[t, i] = self.rows[key][k]
        return out, idx


def render_seed(seed, bank_df, out_dir, r1_dir):
    done = out_dir / f"seed{seed:03d}.done"
    if done.exists():
        return seed, 0.0
    t0 = time.time()
    bank = IndexedBank(bank_df)
    d = np.load(r1_dir / f"seed{seed:03d}.npz")
    rng = np.random.default_rng([seed, 202, 1])
    N = d["stances_ramp"].shape[1]
    styles = np.array(rng.choice(tc.STYLES, size=N, p=STYLE_MIX))
    payload = dict(seed=seed, agent_styles=styles, ts=d["ts"], style_mix=STYLE_MIX)
    for cond in ("ramp", "ctrl"):
        s_true = d[f"stances_{cond}"]
        s_hat, idx = bank.render_indexed(s_true, styles, rng)
        payload[f"shat_{cond}"] = s_hat
        payload[f"bank_idx_{cond}"] = idx
        payload[f"misread_daily_{cond}"] = (s_hat != s_true).mean(1)
        ts, S = pl.curvature_series(s_hat, tw=TW, dt=DT, w0=W0)
        payload[f"series_{cond}_text"] = np.column_stack([S["nedge"], S["mass"], S["kplus"], S["beta"], S["kall"]])
        payload[f"tau_obs_{cond}"] = d[f"tau_obs_{cond}"]
    np.savez_compressed(out_dir / f"seed{seed:03d}.npz", **payload)
    done.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    return seed, time.time() - t0


def stage_text(n_seeds, jobs):
    out_dir = OUT / "text_d0.5"
    if (out_dir / "render.done").exists():
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    bank_df = pd.read_parquet(BANK)[["style", "stance", "event", "read_stance"]]
    (out_dir / "config.json").write_text(json.dumps(dict(
        bank=str(BANK.relative_to(ROOT)), style_mix=STYLE_MIX, tw=TW, dt=DT, w0=W0, n_seeds=n_seeds,
        seed_rng="[seed, 202, 1]", styles=tc.STYLES), indent=2))
    t0 = time.time()
    res = Parallel(n_jobs=jobs)(delayed(render_seed)(s, bank_df, out_dir, OUT / "delta0.5") for s in range(n_seeds))
    times = [t for _, t in res if t > 0]
    print(f"[text] new={len(times)} mean {np.mean(times) if times else 0:.0f}s wall {time.time()-t0:.0f}s", flush=True)
    (out_dir / "render.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    ap.add_argument("--jobs", type=int, default=20)
    ap.add_argument("--n-seeds", type=int, default=100)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage in ("sweeps", "all"):
        stage_sweeps(a.jobs)
        (OUT / "part2_sweeps.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    if a.stage in ("ensemble", "all"):
        for delta in (0.5, 2.0):
            stage_ensemble(delta, a.n_seeds, a.jobs)
        (OUT / "part2_ensemble.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    if a.stage in ("text", "all"):
        stage_text(a.n_seeds, a.jobs)
        (OUT / "part2_text.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


if __name__ == "__main__":
    main()
