"""Critical-slowing-down baselines (Scheffer et al. 2009 style) on the order parameter.

All indicators are strictly causal: the value at day t uses days (t - w, t]."""

from __future__ import annotations

import numpy as np
from scipy.stats import kendalltau


def rolling_variance(x, w=30):
    x = np.asarray(x, dtype=float)
    out = np.full(len(x), np.nan)
    for t in range(w - 1, len(x)):
        out[t] = np.var(x[t - w + 1:t + 1], ddof=1)
    return out


def rolling_ac1(x, w=30):
    """Lag-1 autocorrelation of x over the trailing window of length w."""
    x = np.asarray(x, dtype=float)
    out = np.full(len(x), np.nan)
    for t in range(w - 1, len(x)):
        seg = x[t - w + 1:t + 1]
        a, b = seg[:-1], seg[1:]
        sa, sb = a.std(), b.std()
        if sa > 1e-12 and sb > 1e-12:
            out[t] = np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb)
        else:
            out[t] = 0.0
    return out


def kendall_trend(x, t=None):
    """Descriptive Kendall tau of an indicator against time (NaNs dropped)."""
    x = np.asarray(x, dtype=float)
    if t is None:
        t = np.arange(len(x))
    ok = np.isfinite(x)
    if ok.sum() < 5:
        return np.nan
    tau, _ = kendalltau(np.asarray(t)[ok], x[ok])
    return float(tau)


def sample_at(ts, daily_series):
    """Read a daily series at snapshot days ts (value on the last day of the window, ts-1)."""
    daily_series = np.asarray(daily_series, dtype=float)
    return daily_series[np.asarray(ts) - 1]
