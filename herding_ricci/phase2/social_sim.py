"""Rung 1: a price-free social crowd with a calculable tipping point.

N agents hold a stance s_i in {-1, 0, +1} (against / neutral / for). Each day every
agent redraws its stance synchronously from the Brock-Durlauf discrete-choice rule

    P(s_i = k) ∝ exp( h_i k + J m_i k - Δ k² ),     m_i = mean stance of the accounts i follows,

which is the mean-field spin-1 Ising (Blume-Capel) model. h_i is a private lean, J the
weight on the feed (the herding knob), Δ the cost of taking a side.
"""

from __future__ import annotations

import numpy as np

STANCES = np.array([-1, 0, 1])


# ----------------------------------------------------------------------------- theory
def jc_mean_field(delta):
    """Mean-field critical coupling J_c^MF = 1 + e^Δ / 2 (from linearising the MF map)."""
    return 1.0 + 0.5 * np.exp(delta)


def mf_map(m, J, delta):
    """Mean-field self-consistency map m -> 2 sinh(Jm) / (e^Δ + 2 cosh(Jm)) at h = 0."""
    return 2.0 * np.sinh(J * m) / (np.exp(delta) + 2.0 * np.cosh(J * m))


def stance_probs(field, delta):
    """P(k) ∝ exp(field·k - Δk²) for k in (-1, 0, +1); `field` = h + J m (scalar or array)."""
    field = np.asarray(field, dtype=float)[..., None]
    logits = field * STANCES - delta * STANCES ** 2
    logits = logits - logits.max(axis=-1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(axis=-1, keepdims=True)


def chance_agreement(delta, field=0.0):
    """Probability that two independent agents show the same stance: Σ_k P(k)²."""
    p = stance_probs(field, delta)
    return float((p ** 2).sum()), p


def chance_active_agreement(delta, field=0.0):
    """Same, counting only matching non-zero stances: P(+1)² + P(-1)²."""
    p = stance_probs(field, delta)
    return float(p[0] ** 2 + p[2] ** 2)


def tricritical_delta():
    """Δ above which the MF transition is first order: ln 4 (tricritical point at J = 3)."""
    return float(np.log(4.0))


# ------------------------------------------------------------------------------ graphs
def make_er_graph(n=66, mean_degree=10.0, seed=0, max_tries=10_000):
    """Undirected Erdős-Rényi 'follows' graph, resampled until connected with min degree >= 1.

    Returns a (n, n) 0/1 float adjacency matrix; row i lists the accounts i follows.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    rng = np.random.default_rng(seed)
    p = mean_degree / (n - 1)
    for _ in range(max_tries):
        U = rng.random((n, n)) < p
        A = np.triu(U, 1)
        A = (A | A.T).astype(float)
        if A.sum(1).min() >= 1 and connected_components(csr_matrix(A), directed=False)[0] == 1:
            return A
    raise RuntimeError("could not sample a connected ER graph")


def make_complete_graph(n):
    A = np.ones((n, n))
    np.fill_diagonal(A, 0.0)
    return A


def make_sbm_graph(n=66, p_in=0.3, p_out=0.03, seed=0, max_tries=10_000):
    """Two-community stochastic block model (communities of n//2 and n - n//2)."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    rng = np.random.default_rng(seed)
    block = np.zeros(n, dtype=int)
    block[n // 2:] = 1
    P = np.where(block[:, None] == block[None, :], p_in, p_out)
    for _ in range(max_tries):
        U = rng.random((n, n)) < P
        A = np.triu(U, 1)
        A = (A | A.T).astype(float)
        if A.sum(1).min() >= 1 and connected_components(csr_matrix(A), directed=False)[0] == 1:
            return A, block
    raise RuntimeError("could not sample a connected SBM graph")


# --------------------------------------------------------------------------- simulator
def simulate_stances(A, J_sched, delta, h, seed, burn_in=200, J_burn=None, s0=None):
    """Synchronous Brock-Durlauf / Blume-Capel dynamics on the follow graph A.

    A        (N, N) adjacency, row i = accounts i follows (must have degree >= 1)
    J_sched  (T,) coupling on each recorded day
    delta    cost of taking a side
    h        (N,) private leans
    seed     RNG seed
    burn_in  days run (and discarded) at J_burn (default J_sched[0]) before recording

    Returns stances (T, N) int8.
    """
    rng = np.random.default_rng(seed)
    A = np.asarray(A, dtype=float)
    N = A.shape[0]
    Anorm = A / A.sum(1, keepdims=True)
    h = np.asarray(h, dtype=float)
    J_sched = np.asarray(J_sched, dtype=float)
    T = len(J_sched)
    pen = delta * STANCES[None, :] ** 2

    s = rng.choice(STANCES, size=N) if s0 is None else np.asarray(s0).copy()
    out = np.empty((T, N), dtype=np.int8)

    def step(s, J):
        m = Anorm @ s
        logits = (h + J * m)[:, None] * STANCES[None, :] - pen
        logits -= logits.max(1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(1, keepdims=True)
        u = rng.random(N)
        idx = (u[:, None] > p.cumsum(1)).sum(1)
        return STANCES[np.minimum(idx, 2)]

    Jb = J_sched[0] if J_burn is None else J_burn
    for _ in range(burn_in):
        s = step(s, Jb)
    for t in range(T):
        s = step(s, J_sched[t])
        out[t] = s
    return out


def order_parameter(stances):
    """M(t) = (1/N) Σ_i s_i(t)."""
    return stances.mean(axis=1)


def susceptibility(stances):
    """Finite-size susceptibility χ = N ( <M²> - <|M|>² ) over the recorded days."""
    M = order_parameter(stances)
    return float(stances.shape[1] * (np.mean(M ** 2) - np.mean(np.abs(M)) ** 2))


def tau_obs(M, thr=0.5, smooth=7, hold=10):
    """Observed tipping day: first day the causal `smooth`-day mean of |M| exceeds `thr`
    and stays above it for `hold` consecutive days. None if never."""
    a = np.abs(np.asarray(M, dtype=float))
    c = np.cumsum(np.insert(a, 0, 0.0))
    roll = np.full(len(a), np.nan)
    roll[smooth - 1:] = (c[smooth:] - c[:-smooth]) / smooth
    above = roll > thr
    for t in range(len(a) - hold + 1):
        if above[t:t + hold].all():
            return int(t)
    return None


# --------------------------------------------------------------------------- schedules
def ramp_schedule(J_star, T=300, start=0.6, slope=0.8):
    """J(t) = J* (start + slope t/T). With (0.6, 0.8) it reaches J* at t_c = T/2."""
    t = np.arange(T)
    return J_star * (start + slope * t / T)


def control_schedule(J_star, T=300):
    """Same slope as the ramp but shifted down: peaks at 0.9 J*, never tips."""
    return ramp_schedule(J_star, T, start=0.1, slope=0.8)


def ramp_tc(T=300, start=0.6, slope=0.8):
    """Day on which the ramp reaches J*: (1 - start)/slope · T."""
    return (1.0 - start) / slope * T
