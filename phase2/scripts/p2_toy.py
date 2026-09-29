"""Part 2 toy: five people on a chain, twelve days, the crowd model printed step by step.

Chain follower graph A-B-C-D-E (each follows its neighbours), Delta = 0.5, private leans h given,
J ramped from 0.5 to 3.0 over the twelve days. Stances are sampled with a fixed seed; the printed
numbers are stable. Then the same GeomHerd walkthrough as the Part 1 toy (Tw = 4, w0 = 0.5)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from toy_pipeline import walkthrough, matrix_df, edge_table, actions_df, AGENTS  # noqa: E402
from herding_ricci.phase2 import social_sim as ss  # noqa: E402

DELTA = 0.5
H = np.array([+0.3, 0.0, -0.2, +0.1, 0.0])       # private leans (A slightly for, C slightly against)
J_SCHED = np.linspace(0.5, 3.0, 12)
SEED = 4
S0 = np.array([1, 0, -1, 0, 0])                 # day-0 stances (before day 1)
LABELS = {-1: "against", 0: "silent", 1: "for"}


def chain_graph(n=5):
    A = np.zeros((n, n))
    for i in range(n - 1):
        A[i, i + 1] = A[i + 1, i] = 1.0
    return A


def simulate(seed=SEED):
    """Same rule as social_sim.simulate_stances, unrolled so every intermediate is kept."""
    A = chain_graph()
    Anorm = A / A.sum(1, keepdims=True)
    rng = np.random.default_rng(seed)
    s = S0.copy()
    feeds, probs, stances = [], [], []
    for J in J_SCHED:
        m = Anorm @ s
        p = ss.stance_probs(H + J * m, DELTA)
        u = rng.random(len(s))
        idx = (u[:, None] > p.cumsum(1)).sum(1)
        s = ss.STANCES[np.minimum(idx, 2)]
        feeds.append(m); probs.append(p); stances.append(s.copy())
    return dict(A=A, feeds=np.array(feeds), probs=np.array(probs), stances=np.array(stances),
                M=np.array(stances).mean(1), J=J_SCHED, seed=seed)


def probability_arithmetic(sim, agent=1, day=6):
    """Spell out P(-1), P(0), P(+1) for one agent on one day."""
    i, t = agent, day - 1
    m = sim["feeds"][t, i]; J = sim["J"][t]; h = H[i]
    field = h + J * m
    logits = {k: field * k - DELTA * k ** 2 for k in (-1, 0, 1)}
    ex = {k: np.exp(v) for k, v in logits.items()}
    Z = sum(ex.values())
    lines = [f"agent {AGENTS[i]}, day {day}: h = {h:+.2f}, J = {J:.3f}, feed mean m = {m:+.3f}",
             f"  field  h + J m = {field:+.4f}",
             f"  exponent for k = -1: -(field) - Delta = {logits[-1]:+.4f}  -> e^ = {ex[-1]:.4f}",
             f"  exponent for k =  0:  0                = {logits[0]:+.4f}  -> e^ = {ex[0]:.4f}",
             f"  exponent for k = +1: +(field) - Delta = {logits[1]:+.4f}  -> e^ = {ex[1]:.4f}",
             f"  Z = {ex[-1]:.4f} + {ex[0]:.4f} + {ex[1]:.4f} = {Z:.4f}",
             f"  P(against) = {ex[-1]/Z:.3f}   P(silent) = {ex[0]/Z:.3f}   P(for) = {ex[1]/Z:.3f}",
             f"  (pipeline value: {np.round(sim['probs'][t, i], 3).tolist()})"]
    return "\n".join(lines)


def smooth3(x, w=3):
    """Causal 3-day mean of |M| (the toy's version of the 7-day rule used at full scale)."""
    c = np.cumsum(np.insert(np.asarray(x, float), 0, 0.0))
    out = np.empty(len(x))
    for t in range(len(x)):
        lo = max(0, t + 1 - w)
        out[t] = (c[t + 1] - c[lo]) / (t + 1 - lo)
    return out


def run(seed=SEED):
    sim = simulate(seed)
    out = walkthrough(sim["stances"], tw=4, w0=0.5, alpha=0.5, k=0.1, h=1.0)
    M = sim["M"]
    out.update(sim)
    out["M_smooth"] = smooth3(np.abs(M))
    ev = np.nonzero(out["M_smooth"] > 0.5)[0]
    out["tau_star"] = int(ev[0]) + 1 if len(ev) else None
    out["lead"] = (out["tau_star"] - out["alarm_day"]) if (out["tau_star"] and out["alarm_day"]) else None
    return out


def summary_table(out):
    rows = []
    for d, kb, S in zip(out["days"], out["kbar_plus"], out["cusum"]):
        sn = out["snaps"][d]
        rows.append({"day": int(d), "J": round(float(out["J"][d - 1]), 3), "edges kept": int((sn["W"] > 0).sum() // 2),
                     "kappa_bar_plus": round(kb, 4), "CUSUM S_t": round(float(S), 4),
                     "alarm": "ALARM" if S > out["h"] else "", "M": round(float(out["M"][d - 1]), 2),
                     "|M| 3-day mean": round(float(out["M_smooth"][d - 1]), 2),
                     "event": "EVENT" if out["M_smooth"][d - 1] > 0.5 else ""})
    return pd.DataFrame(rows)


def feed_table(out):
    return pd.DataFrame(np.round(out["feeds"].T, 2), index=AGENTS, columns=[f"day {t}" for t in range(1, 13)])


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "scan":
        for sd in range(40):
            o = run(sd)
            print(sd, "alarm", o["alarm_day"], "tau*", o["tau_star"], "lead", o["lead"], "M", np.round(o["M"], 2).tolist(), "kb", np.round(o["kbar_plus"], 2).tolist())
        sys.exit()
    out = run()
    print("feed means m_i(t):"); print(feed_table(out).to_string(), "\n")
    print(probability_arithmetic(out, agent=1, day=6), "\n")
    print(actions_df(out["stances"], labels=LABELS).to_string(), "\n")
    print("M(t):", np.round(out["M"], 2).tolist(), "\n")
    for d in (8,):
        print(f"--- day {d} ---"); print(matrix_df(out["snaps"][d]["W"]).to_string())
        print(matrix_df(out["snaps"][d]["mus"]).to_string()); print(edge_table(out["snaps"][d]).to_string())
    print(summary_table(out).to_string())
    print(f"\nalarm day {out['alarm_day']}, tau* {out['tau_star']}, lead {out['lead']}")
