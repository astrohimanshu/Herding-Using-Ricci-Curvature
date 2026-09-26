"""Rung 2: render Rung 1 (Δ = 0.5) seeds through the text channel and run GeomHerd on
(ii) the classifier-read stances, (iii) the de-biased agreement graph, (iv) matched synthetic noise.
Pipeline (i), true stances, is the Rung 1 primary series already on disk.

Per seed and difficulty writes results/phase2_rung2/<D>/seed{sss}.npz (+ .done).
Usage: uv run python scripts/phase2_rung2_render.py --difficulty D1 --seeds 0-49 --jobs 10"""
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
from herding_ricci import pipeline as pl  # noqa: E402
from herding_ricci.phase2 import text_channel as tc  # noqa: E402

R1 = ROOT / "results" / "phase2_rung1" / "delta0.5"
R2 = ROOT / "results" / "phase2_rung2"
TW, DT, W0 = 20, 3, 0.5


def pack(ts, S):
    return np.column_stack([S["nedge"], S["mass"], S["kplus"], S["beta"], S["kall"]])


def one_seed(seed, difficulty, bank_df, out_dir):
    done = out_dir / f"seed{seed:03d}.done"
    if done.exists():
        return seed, 0.0
    t0 = time.time()
    bank = tc.CommentBank(bank_df)
    conf = {st: bank.confusion(st) for st in tc.STYLES}
    d = np.load(R1 / f"seed{seed:03d}.npz")
    rng = np.random.default_rng([seed, 202, {"D0": 0, "D1": 1, "D2": 2}[difficulty]])
    N = d["stances_ramp"].shape[1]
    styles = tc.assign_styles(N, difficulty, rng)
    C_agents = np.stack([conf[s] for s in styles])
    C_agents = C_agents + 1e-6 * np.eye(3)                 # numerical safety for the inverse
    C_agents /= C_agents.sum(2, keepdims=True)
    payload = dict(seed=seed, difficulty=difficulty, agent_styles=styles, ts=d["ts"])
    for cond in ("ramp", "ctrl"):
        s_true = d[f"stances_{cond}"]
        s_hat = bank.render(s_true, styles, rng)
        s_syn = tc.synthetic_noise(s_true, styles, conf, rng)
        payload[f"shat_{cond}"] = s_hat
        payload[f"misread_daily_{cond}"] = (s_hat != s_true).mean(1)
        payload[f"misread_daily_syn_{cond}"] = (s_syn != s_true).mean(1)
        ts, S = pl.curvature_series(s_hat, tw=TW, dt=DT, w0=W0)
        payload[f"series_{cond}_text"] = pack(ts, S)
        ts, S = pl.curvature_series(s_hat, tw=TW, dt=DT, w0=W0,
                                    graph_fn=lambda win: tc.debiased_agreement_graph(win, C_agents, W0))
        payload[f"series_{cond}_debiased"] = pack(ts, S)
        ts, S = pl.curvature_series(s_syn, tw=TW, dt=DT, w0=W0)
        payload[f"series_{cond}_synthetic"] = pack(ts, S)
        payload[f"tau_obs_{cond}"] = d[f"tau_obs_{cond}"]
    np.savez_compressed(out_dir / f"seed{seed:03d}.npz", **payload)
    done.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    return seed, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--difficulty", default="D1")
    ap.add_argument("--seeds", default="0-49")
    ap.add_argument("--jobs", type=int, default=10)
    a = ap.parse_args()
    lo, hi = map(int, a.seeds.split("-"))
    out_dir = R2 / a.difficulty
    out_dir.mkdir(parents=True, exist_ok=True)
    bank_df = pd.read_parquet(R2 / "bank_main_read.parquet")[["style", "stance", "event", "read_stance"]]
    (out_dir / "config.json").write_text(json.dumps(vars(a) | dict(tw=TW, dt=DT, w0=W0), indent=2))
    t0 = time.time()
    res = Parallel(n_jobs=a.jobs)(delayed(one_seed)(s, a.difficulty, bank_df, out_dir) for s in range(lo, hi + 1))
    times = [t for _, t in res if t > 0]
    print(f"[render] {a.difficulty} seeds {a.seeds}: new={len(times)} mean {np.mean(times) if times else 0:.0f}s "
          f"wall {time.time()-t0:.0f}s")
    (out_dir / "render.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


if __name__ == "__main__":
    main()
