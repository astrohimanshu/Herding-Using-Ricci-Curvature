"""Reduced-fidelity CWS market simulator (Cividino, Westphal & Sornette 2023), Phase 1 version.

This is the simulator of notebooks/phase1_poc.ipynb, section 1, lifted unchanged so that Part 1
can be re-run from scripts. Parameters are the Phase 1 values; the SeedSequence(42) spawn table
is the Phase 1 table (child 0 = subcritical demo, child 4 = herding demo, children 21-30 = the
constant-coupling regression seeds)."""

from __future__ import annotations

import numpy as np

SEED = 42
N_AGENTS = 66
N_ASSETS = 4
T_STEPS = 1200
BURN_IN = 120
LAMBDA_UPD = 0.30
SIGMA_MKT = 0.08
SIGMA_ASSET = 0.25
SIGMA_PRIV = 0.045
N_CONTRA = 20
GAMMA_CONTRA = 1.0
PAIN_LO, PAIN_HI = 0.03, 0.14
C_MOM = 3.0
THETA_MOM = 0.95
LAMBDA_IMPACT = 0.70
PHI_FUND = 0.015
PHI_REBAL = 0.06
SIGMA_PRICE = 0.002
S_THRESH = 0.070
P0 = 100.0
U_MKT = np.ones(N_ASSETS) / 2.0
KAPPA_C_RAW = N_AGENTS / ((N_AGENTS - N_CONTRA) - GAMMA_CONTRA * N_CONTRA)

THETA_EVENT = 0.50
VA_SMOOTH = 20
KAPPA_SUB = 0.5
KAPPA_SUPER = 1.8
DEMO_CHILD = 4
C_CHILDREN = list(range(21, 31))


def children(n=128):
    """SeedSequence(42) spawn table; the first 64 entries equal the Phase 1 table."""
    return np.random.SeedSequence(SEED).spawn(n)


def kappa_const(v, T=T_STEPS):
    return np.full(T, float(v))


def kappa_plateau(k0, k_pl, k_end, t0, t1, t2, t3, T=T_STEPS):
    """Base k0 -> ramp to k_pl over [t0,t1] -> hold -> deepen to k_end over [t2,t3]."""
    ks = np.full(T, float(k0))
    ks[t0:t1] = np.linspace(k0, k_pl, t1 - t0)
    ks[t1:t2] = k_pl
    ks[t2:t3] = np.linspace(k_pl, k_end, t3 - t2)
    ks[t3:] = k_end
    return ks


KAPPA_B = kappa_plateau(0.5, 1.02, 1.8, 430, 470, 900, 1100)   # Phase 1 trajectory (b)


def simulate(kappa_schedule, seed):
    """Reduced-fidelity CWS market. Returns spins, actions, prices, returns, V_a."""
    rng = np.random.default_rng(seed)
    N, NA, T = N_AGENTS, N_ASSETS, T_STEPS
    lam = LAMBDA_UPD
    b = rng.normal(0.0, SIGMA_PRIV, size=(N, NA))
    contra = np.zeros(N, dtype=bool); contra[:N_CONTRA] = True
    pain = rng.uniform(PAIN_LO, PAIN_HI, size=N)
    flipped = np.zeros(N, dtype=bool)
    S = np.clip(b + 0.05 * rng.normal(size=(N, NA)), -0.6, 0.6)
    logP = np.full(NA, np.log(P0)); logF = logP.copy()
    H = np.zeros(NA)
    spins = np.empty((T, N, NA), dtype=np.float32)
    prices = np.empty((T, NA)); rets = np.zeros((T, NA)); Ms = np.empty((T, NA))
    n_flipped = np.zeros(T, dtype=int)
    r_soc = KAPPA_C_RAW
    for t in range(-BURN_IN, T):
        k = kappa_schedule[t] if t >= 0 else 0.5
        M = S.mean(axis=0)
        conf = np.where((contra & ~flipped)[:, None], -GAMMA_CONTRA, 1.0)
        field = k * (r_soc * conf * M[None, :] + C_MOM * H[None, :]) + b
        mis = (logP - logF).mean()
        herd = S[~contra].mean()
        herd_sign = np.sign(herd) if abs(herd) > 1e-12 else 1.0
        flipped |= contra & (mis * herd_sign > pain)
        noise = (SIGMA_MKT * rng.normal(size=(N, 1)) * U_MKT[None, :]
                 + SIGMA_ASSET * rng.normal(size=(N, NA)))
        S_new = (1.0 - lam) * S + lam * (field + noise)
        S_new /= np.maximum(1.0, np.linalg.norm(S_new, axis=1, keepdims=True))
        d_noise = S_new.mean(axis=0) - S.mean(axis=0)
        S = S_new
        x_mis = logP - logF
        d_fund = -PHI_FUND * x_mis - PHI_REBAL * (x_mis - x_mis.mean())
        r = LAMBDA_IMPACT * (d_noise + d_fund) + SIGMA_PRICE * rng.normal(size=NA)
        logP = logP + r
        H = THETA_MOM * H + (1.0 - THETA_MOM) * r
        if t >= 0:
            spins[t] = S; prices[t] = np.exp(logP); rets[t] = r; Ms[t] = M
            n_flipped[t] = int(flipped.sum())
    actions = np.where(np.abs(spins[:, :, 0]) > S_THRESH,
                       np.sign(spins[:, :, 0]), 0.0).astype(np.int8)
    Va = np.abs(actions.mean(axis=1))
    return dict(spins=spins, actions=actions, Va=Va, prices=prices, rets=rets,
                M=Ms, n_flipped=n_flipped)


def smooth_causal(x, w=VA_SMOOTH):
    """Trailing rolling mean: value at t averages x[t-w+1..t] (no future data)."""
    c = np.cumsum(np.insert(np.asarray(x, dtype=float), 0, 0.0))
    out = np.empty(len(x))
    out[w - 1:] = (c[w:] - c[:-w]) / w
    for i in range(min(w - 1, len(x))):
        out[i] = c[i + 1] / (i + 1)
    return out


def up_crossings(x, thr):
    x = np.asarray(x)
    return int(((x[:-1] <= thr) & (x[1:] > thr)).sum())


def tau_star(Va):
    """Herding event: first crossing of the causally smoothed order parameter above 0.5."""
    idx = np.nonzero(smooth_causal(Va) > THETA_EVENT)[0]
    return int(idx[0]) if len(idx) else None


def csad_series(rets):
    """CCK cross-sectional absolute deviation per step, and the market return."""
    Rm = rets.mean(axis=1)
    return np.abs(rets - Rm[:, None]).mean(axis=1), Rm
