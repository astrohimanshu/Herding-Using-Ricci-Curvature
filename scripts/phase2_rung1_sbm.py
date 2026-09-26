"""Rung 1 bonus: two-community crowd (SBM p_in = 0.3, p_out = 0.03). 'Camps' = community
leans h = ±0.3 (M stays near 0 while the agreement graph splits); 'consensus' = h ≈ 0.
Tracks beta-minus, component count and modularity of the agreement graph against M(t).

Writes results/phase2_rung1/sbm/sbm_series.csv (+ sbm.done)."""
import argparse
import json
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from herding_ricci import pipeline as pl  # noqa: E402
from herding_ricci.phase2 import social_sim as ss  # noqa: E402

OUT = ROOT / "results" / "phase2_rung1" / "sbm"
N, T, BURN, TW, DT = 66, 300, 200, 20, 3


def one(seed, cond, J_star, delta, A, block):
    rng = np.random.default_rng([seed, 404])
    h = rng.normal(0.0, 0.1, N) + (0.3 * np.where(block == 0, 1.0, -1.0) if cond == "camps" else 0.0)
    st = ss.simulate_stances(A, ss.ramp_schedule(J_star, T), delta, h, seed, burn_in=BURN)
    M = ss.order_parameter(st)
    Mc = np.array([st[:, block == b].mean(1) for b in (0, 1)])
    rows = []
    for t in range(TW, T + 1, DT):
        W = pl.agreement_graph(st[t - TW:t])
        edges, kap, _, _ = pl.snapshot_curvature(W)
        G = nx.from_numpy_array(W)
        comps = [c for c in nx.connected_components(G) if len(c) >= 3]
        mod = nx.community.modularity(G, [set(np.nonzero(block == 0)[0]), set(np.nonzero(block == 1)[0])], weight="weight") if G.number_of_edges() else np.nan
        cross = int(sum(block[i] != block[j] for i, j in edges)) if len(edges) else 0
        rows.append(dict(seed=seed, condition=cond, snapshot_day=t, M=float(M[t - 1]), M_comm0=float(Mc[0, t - 1]), M_comm1=float(Mc[1, t - 1]),
                         n_edges=len(kap), n_cross_edges=cross, beta_minus=float((kap < -0.1).mean()) if len(kap) else 0.0,
                         mass=float(kap[kap > 0.1].sum() / max(len(kap), 120)) if len(kap) else 0.0, n_components=len(comps), modularity=float(mod)))
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n-seeds", type=int, default=10); ap.add_argument("--jobs", type=int, default=6); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jc = json.loads((ROOT / "results" / "phase2_rung1" / "sweeps" / "jc_star.json").read_text())["0.5"]["J_c_star"]
    A, block = ss.make_sbm_graph(N, 0.3, 0.03, seed=2000)
    np.save(OUT / "sbm_graph.npy", A); np.save(OUT / "sbm_block.npy", block)
    t0 = time.time()
    rows = Parallel(n_jobs=a.jobs)(delayed(one)(s, c, jc, 0.5, A, block) for c in ("camps", "consensus") for s in range(a.n_seeds))
    df = pd.DataFrame([r for rr in rows for r in rr]); df.to_csv(OUT / "sbm_series.csv", index=False)
    (OUT / "config.json").write_text(json.dumps(dict(vars(a), N=N, T=T, burn_in=BURN, tw=TW, dt=DT, J_star=jc, delta=0.5, p_in=0.3, p_out=0.03,
                                                        graph_seed=2000, mean_degree=float(A.sum(1).mean()), lean=0.3), indent=2))
    (OUT / "sbm.done").write_text(time.strftime("%Y-%m-%d %H:%M:%S")); print(f"[sbm] done {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
