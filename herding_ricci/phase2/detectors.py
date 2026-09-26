"""Strictly causal change detectors on a snapshot series.

rolling_zscore : z_t = (x_t - mean(x_{t-L..t-1})) / std(x_{t-L..t-1})   (baseline excludes t)
cusum          : Page (1954) one-sided CUSUM on the z-scores, S_t = max(0, S_{t-1} + z_t - k)

Both use a rolling baseline estimated *within* the run (no fixed global baseline), which is
the design GeomHerd uses for its rolling-baseline CUSUM on kappa-bar-plus."""

from __future__ import annotations

import numpy as np

Z_WINDOW = 15      # snapshots in the rolling baseline (15 snapshots x 3 days = 45 days)
Z_MIN = 8          # minimum baseline length before a score is emitted
CUSUM_K = 0.5      # CUSUM allowance (in baseline standard deviations)
EPS = 1e-9


def rolling_zscore(x, L=Z_WINDOW, min_periods=Z_MIN, sd_floor=EPS):
    """sd_floor: minimum baseline standard deviation, in the units of x. It stops a
    frozen baseline (e.g. an empty graph for 45 days) from turning the first tiny move
    into an astronomically large z-score."""
    x = np.asarray(x, dtype=float)
    z = np.full(len(x), np.nan)
    for t in range(len(x)):
        lo = max(0, t - L)
        base = x[lo:t]
        base = base[np.isfinite(base)]
        if len(base) < min_periods or not np.isfinite(x[t]):
            continue
        sd = base.std(ddof=1)
        z[t] = (x[t] - base.mean()) / max(sd, sd_floor, EPS)
    return z


def cusum(z, k=CUSUM_K):
    z = np.asarray(z, dtype=float)
    S = np.full(len(z), np.nan)
    acc = 0.0
    started = False
    for t in range(len(z)):
        if not np.isfinite(z[t]):
            if started:
                S[t] = acc
            continue
        started = True
        acc = max(0.0, acc + z[t] - k)
        S[t] = acc
    return S


def scores_for(x, L=Z_WINDOW, k=CUSUM_K, sd_floor=EPS):
    """Return dict with both detector statistics for one series."""
    z = rolling_zscore(x, L, sd_floor=sd_floor)
    return {"zscore": z, "cusum": cusum(z, k)}


def first_alarm(ts, score, thr):
    """First snapshot time at which score > thr (None if never)."""
    idx = np.nonzero(np.nan_to_num(score, nan=-np.inf) > thr)[0]
    return int(ts[idx[0]]) if len(idx) else None
