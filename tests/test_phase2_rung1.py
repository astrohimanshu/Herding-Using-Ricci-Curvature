"""Rung 1 unit checks: mean-field formulas, chance agreement, simulator invariants,
and the pipeline port agreeing with the Phase 1 toy numbers."""
import numpy as np

from herding_ricci import pipeline as pl
from herding_ricci.phase2 import social_sim as ss
from herding_ricci.phase2 import detectors as det
from herding_ricci.phase2 import evaluate as ev


def test_mean_field_worked_numbers():
    assert np.isclose(ss.jc_mean_field(0.5), 1.8244, atol=1e-3)
    assert np.isclose(ss.jc_mean_field(2.0), 4.6945, atol=1e-3)
    # linearisation: slope of the MF map at m = 0 equals J / J_c^MF
    for d in (0.5, 2.0):
        J = ss.jc_mean_field(d)
        eps = 1e-6
        assert np.isclose(ss.mf_map(eps, J, d) / eps, 1.0, atol=1e-4)


def test_chance_agreement_worked_numbers():
    c, p = ss.chance_agreement(0.5)
    assert np.isclose(p[1], 0.452, atol=2e-3) and np.isclose(c, 0.354, atol=2e-3)
    c2, p2 = ss.chance_agreement(2.0)
    assert np.isclose(p2[1], 0.787, atol=2e-3) and np.isclose(c2, 0.642, atol=2e-3)


def test_simulator_shapes_and_values():
    A = ss.make_er_graph(20, 5.0, seed=1)
    assert A.sum(1).min() >= 1 and np.allclose(A, A.T)
    st = ss.simulate_stances(A, np.full(50, 0.5), 0.5, np.zeros(20), seed=0, burn_in=10)
    assert st.shape == (50, 20) and set(np.unique(st)) <= {-1, 0, 1}


def test_supercritical_orders_and_subcritical_does_not():
    A = ss.make_complete_graph(200)
    hi = ss.simulate_stances(A, np.full(300, 3.0), 0.5, np.zeros(200), 0, burn_in=200)
    lo = ss.simulate_stances(A, np.full(300, 0.5), 0.5, np.zeros(200), 0, burn_in=200)
    assert np.abs(ss.order_parameter(hi)).mean() > 0.5
    assert np.abs(ss.order_parameter(lo)).mean() < 0.2


def test_tau_obs():
    M = np.zeros(100); M[40:] = 0.9
    assert ss.tau_obs(M) == 43          # 7-day mean = 4x0.9/7 = 0.514 first exceeds 0.5 on day 43
    assert ss.tau_obs(np.zeros(100)) is None


def test_pipeline_port_matches_phase1_toys():
    toy = np.array([[+1, +1, -1, 0], [+1, +1, 0, +1], [-1, -1, -1, -1],
                    [+1, +1, 0, +1], [0, +1, +1, 0], [+1, +1, -1, 0]])
    W = pl.agreement_graph(toy)
    assert np.isclose(W[0, 1], 5 / 6) and np.isclose(W[0, 3], 4 / 6) and W[1, 3] == 0.0
    Wtri = np.zeros((6, 6))
    for blk in (range(3), range(3, 6)):
        for i in blk:
            for j in blk:
                if i < j:
                    Wtri[i, j] = Wtri[j, i] = 0.9
    Wtri[2, 3] = Wtri[3, 2] = 0.6
    edges, kap, _, _ = pl.snapshot_curvature(Wtri)
    k = {tuple(e): v for e, v in zip(map(tuple, edges), kap)}
    assert np.isclose(k[(0, 1)], 0.75, atol=1e-6) and np.isclose(k[(2, 3)], -0.875, atol=1e-6)


def test_active_agreement_ignores_shared_silence():
    win = np.zeros((10, 3), int)          # everybody neutral for 10 days
    assert pl.agreement_graph(win).sum() > 0           # primary: full agreement
    assert pl.agreement_graph(win, active_only=True).sum() == 0


def test_detectors_causal_and_auroc():
    x = np.zeros(40); x[30:] = 5.0
    z = det.rolling_zscore(x)
    assert np.isnan(z[:8]).all() and np.nanmax(z[:30]) <= 1e-6 and z[30] > 3
    S = det.cusum(z)
    assert S[35] > S[30] >= 0
    assert ev.auroc([1, 2, 3], [0, 0.5]) == 1.0 and ev.auroc([0, 0], [0, 0]) == 0.5
