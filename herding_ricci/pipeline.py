"""Agreement graph -> lazy-walk kernels -> exact-LP Wasserstein-1 -> Ollivier-Ricci curvature.

This is the Phase 1 pipeline (notebooks/phase1_poc.ipynb, sections 2-7) lifted into a
module. The arithmetic is unchanged; the notebook constants (TW, W0, DT, ALPHA, KAPPA_PM,
E_MIN) became keyword arguments whose defaults are the Phase 1 values.

Invariants (GeomHerd, arXiv:2605.11645):
  * edges are binary windowed action-agreement (Eq. 1), sparsified at w > w0 (strict);
  * edge length d(i, j) = w(i, j)  (never 1 - w, never -log w);
  * ground metric = shortest paths on the thresholded graph (scipy Dijkstra);
  * Wasserstein-1 is the exact linear programme (POT ``ot.emd2``), never Sinkhorn;
  * lazy-walk kernel with laziness alpha = 0.5; sign split at kappa = +/-0.1.
"""

from __future__ import annotations

import numpy as np
import ot
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

# Phase 1 defaults (paper values)
TW = 100
W0 = 0.5
DT = 10
ALPHA = 0.5
KAPPA_PM = 0.1
E_MIN = 120


def agreement_graph(actions_win, w0=W0, active_only=False):
    """Windowed agreement weights (Eq. 1), sparsified at w > w0. Diagonal = 0.

    actions_win: (Tw, N) integer matrix with entries in {-1, 0, +1}.
    active_only: if True only matching non-zero actions count as agreement
                 (the Rung 1 "active agreement" sensitivity variant).
    """
    Tw = actions_win.shape[0]
    W = np.zeros((actions_win.shape[1],) * 2)
    classes = (-1, 1) if active_only else (-1, 0, 1)
    for c in classes:
        Ec = (actions_win == c).astype(np.float64)
        W += Ec.T @ Ec
    W /= Tw
    np.fill_diagonal(W, 0.0)
    W[W <= w0] = 0.0
    return W


def walk_kernels(W, alpha=ALPHA):
    """One-step lazy random-walk kernel for every node (rows sum to 1)."""
    N = W.shape[0]
    rowsum = W.sum(axis=1)
    mus = np.zeros((N, N))
    nz = rowsum > 0
    mus[nz] = (1 - alpha) * W[nz] / rowsum[nz, None]
    mus[np.arange(N), np.arange(N)] += alpha
    return mus


def w1_kernels(mu_i, mu_j, D):
    """Exact-LP W1 between two walk kernels, restricted to the union support."""
    sup = np.nonzero(mu_i + mu_j)[0]
    a = mu_i[sup]
    b = mu_j[sup]
    return float(ot.emd2(a / a.sum(), b / b.sum(), D[np.ix_(sup, sup)]))


def snapshot_curvature(W, alpha=ALPHA):
    """Exact OR curvature for every edge in a component of size >= 3.

    Returns (edges (m, 2), kappas (m,), D, mus). Isolated dyads are excluded because
    their curvature is identically 1 (Phase 1 convention 1).
    """
    ncomp, labels = connected_components(csr_matrix(W), directed=False)
    keep = np.bincount(labels)[labels] >= 3
    Wk = W * np.outer(keep, keep)
    ii, jj = np.nonzero(np.triu(Wk, 1))
    D = dijkstra(csr_matrix(W), directed=False)
    mus = walk_kernels(W, alpha)
    kap = np.empty(len(ii))
    memo = {}
    for e, (i, j) in enumerate(zip(ii, jj)):
        key = (mus[i].tobytes(), mus[j].tobytes())
        if key not in memo:
            memo[key] = w1_kernels(mus[i], mus[j], D)
        kap[e] = 1.0 - memo[key] / W[i, j]
    edges = np.column_stack([ii, jj]) if len(ii) else np.empty((0, 2), int)
    return edges, kap, D, mus


def curvature_series(actions, tw=TW, dt=DT, w0=W0, alpha=ALPHA, kappa_pm=KAPPA_PM,
                     e_min=E_MIN, active_only=False, graph_fn=None):
    """Pipeline over all snapshots of an action matrix (T, N).

    Snapshot t uses the window actions[t - tw : t] (strictly causal). Frozen windows
    (identical W) are memoised; exactness is untouched. graph_fn(window) -> W may replace
    the Eq. 1 agreement graph (used by the Rung 2 de-biased pipeline); the curvature
    computation downstream is identical.

    Returns (ts, dict) with the Phase 1 tab06/tab07 series:
      nedge  n_edges                 retained edges in components of size >= 3
      mass   m_plus_alarm            sum of kappa over E+ / max(n_edges, e_min)
      kplus  kappa_plus_strict_mean  mean kappa over E+ (0 if E+ empty)
      beta   beta_minus              fraction of edges with kappa < -kappa_pm
      kall   kappa_bar_all_edges     mean kappa over all retained edges
    """
    T = actions.shape[0]
    snap_memo, out, ts = {}, [], []
    for t in range(tw, T + 1, dt):
        win = actions[t - tw:t]
        W = graph_fn(win) if graph_fn is not None else agreement_graph(win, w0=w0, active_only=active_only)
        key = W.tobytes()
        if key not in snap_memo:
            edges, kap, _, _ = snapshot_curvature(W, alpha)
            snap_memo[key] = kap
        kap = snap_memo[key]
        n = len(kap)
        pos = kap[kap > kappa_pm] if n else np.array([])
        ts.append(t)
        out.append((n,
                    pos.sum() / max(n, e_min),
                    pos.mean() if len(pos) else 0.0,
                    (kap < -kappa_pm).mean() if n else 0.0,
                    kap.mean() if n else 0.0))
    o = np.array(out)
    return np.array(ts), dict(nedge=o[:, 0], mass=o[:, 1], kplus=o[:, 2],
                              beta=o[:, 3], kall=o[:, 4])


def first_cross(ts, series, thr):
    idx = np.nonzero(series > thr)[0]
    return int(ts[idx[0]]) if len(idx) else None
