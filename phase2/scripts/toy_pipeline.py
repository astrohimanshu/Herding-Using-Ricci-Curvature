"""Hand-sized GeomHerd walkthrough shared by the Part 1 and Part 2 toys.

Runs the real pipeline functions (herding_ricci.pipeline) on a tiny action/stance table and
returns every intermediate so the notebook can print it: w at each day, the kept edges, the
walk clouds mu, the per-edge kappa, kappa-bar-plus, and a plain CUSUM on kappa-bar-plus."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT  # noqa: E402,F401
from herding_ricci import pipeline as pl  # noqa: E402

AGENTS = ["A", "B", "C", "D", "E"]


def plain_cusum(x, k=0.1, h=1.0):
    """S_t = max(0, S_{t-1} + x_t - k); alarm on the first day S_t > h."""
    S, acc, alarm = [], 0.0, None
    for t, v in enumerate(x):
        acc = max(0.0, acc + v - k)
        S.append(acc)
    return np.array(S)


def walkthrough(actions, tw=4, w0=0.5, alpha=0.5, kappa_pm=0.1, k=0.1, h=1.0, names=AGENTS):
    """actions: (T, N) ints in {-1,0,+1}; day numbering is 1-based in the outputs."""
    actions = np.asarray(actions, dtype=int)
    T, N = actions.shape
    days, snaps = [], {}
    kbar = []
    for t in range(tw, T + 1):
        W = pl.agreement_graph(actions[t - tw:t], w0=w0)
        raw = np.zeros((N, N))
        for c in (-1, 0, 1):
            Ec = (actions[t - tw:t] == c).astype(float)
            raw += Ec.T @ Ec
        raw /= tw
        np.fill_diagonal(raw, 0.0)
        edges, kap, D, mus = pl.snapshot_curvature(W, alpha)
        pos = kap[kap > kappa_pm]
        kb = float(pos.mean()) if len(pos) else 0.0
        kbar.append(kb)
        days.append(t)
        snaps[t] = dict(W=W, raw=raw, edges=edges, kappa=kap, D=D, mus=mus, kbar_plus=kb,
                        n_edges=len(kap))
    kbar = np.array(kbar)
    S = plain_cusum(kbar, k, h)
    alarm_idx = np.nonzero(S > h)[0]
    alarm_day = int(days[alarm_idx[0]]) if len(alarm_idx) else None
    return dict(days=np.array(days), snaps=snaps, kbar_plus=kbar, cusum=S, alarm_day=alarm_day,
                k=k, h=h, tw=tw, w0=w0, alpha=alpha)


def matrix_df(M, names=AGENTS, digits=3):
    return pd.DataFrame(np.round(M, digits), index=names, columns=names)


def edge_table(snap, names=AGENTS):
    rows = []
    for (i, j), kv in zip(snap["edges"], snap["kappa"]):
        rows.append(dict(edge=f"{names[i]}-{names[j]}", w=round(float(snap["W"][i, j]), 3),
                         W1=round(float((1 - kv) * snap["W"][i, j]), 4), kappa=round(float(kv), 4),
                         sign="positive (clique)" if kv > 0.1 else ("negative (bridge)" if kv < -0.1 else "near zero")))
    return pd.DataFrame(rows)


def actions_df(actions, names=AGENTS, labels=None):
    labels = labels or {-1: "sell", 0: "hold", 1: "buy"}
    T = len(actions)
    return pd.DataFrame(np.vectorize(labels.get)(np.asarray(actions).T), index=names,
                        columns=[f"day {t}" for t in range(1, T + 1)])
