import numpy as np
import pytest

from src.env import Market, collusion_index, profit_gain

M = Market()
PN = M.nash_price()
PM = M.monopoly_price()


def test_demand_matches_formula():
    p = np.array([1.6, 1.8])
    e = np.exp((2.0 - p) / 0.25)
    expected = e / (e.sum() + np.exp(0.0))
    assert np.allclose(M.demand(p), expected)


def test_demand_properties():
    q = M.demand([1.5, 1.5])
    assert np.all(q > 0) and q.sum() < 1
    assert q[0] == pytest.approx(q[1])
    q_low = M.demand([1.4, 1.5])
    assert q_low[0] > q[0] and q_low[1] < q[1]  # substitutes


def test_profits():
    p = np.array([1.7, 1.3])
    assert np.allclose(M.profits(p), (p - 1.0) * M.demand(p))
    assert M.profits([1.0, 1.5])[0] == 0.0


def test_best_response_matches_grid():
    grid = np.linspace(1.0, 3.0, 200_001)
    for pr in [1.2, 1.47, 1.9, 2.5]:
        br = M.best_response(pr, 0)
        prof = (grid - 1.0) * np.exp((2 - grid) / 0.25) / (
            np.exp((2 - grid) / 0.25) + np.exp((2 - pr) / 0.25) + 1.0)
        assert br == pytest.approx(grid[np.argmax(prof)], abs=2e-5)
        assert M.best_response(pr, 1) == pytest.approx(br)


def test_nash_no_profitable_deviation():
    assert PN[0] == pytest.approx(PN[1])
    base = M.profits(PN)[0]
    for dev in np.linspace(1.0, 3.0, 20_001):
        assert M.profits([dev, PN[1]])[0] <= base + 1e-12


def test_monopoly_maximizes_joint_profit():
    assert PM[0] == pytest.approx(PM[1])
    best = M.profits(PM).sum()
    g = np.linspace(1.0, 3.0, 401)
    P1, P2 = np.meshgrid(g, g)
    joint = M.profits(np.stack([P1, P2], axis=-1)).sum(axis=-1)
    assert joint.max() <= best + 1e-12
    # also beats asymmetric local perturbations
    for d in [(1e-3, 0), (0, -1e-3), (1e-3, -1e-3)]:
        assert M.profits(PM + np.array(d)).sum() <= best


def test_ordering():
    assert 1.0 < PN[0] < PM[0]
    assert M.profits(PM)[0] > M.profits(PN)[0]


def test_collusion_index():
    T = 100
    assert collusion_index(np.tile(PN, (T, 1)), PN[0], PM[0]) == pytest.approx(0.0)
    assert collusion_index(np.tile(PM, (T, 1)), PN[0], PM[0]) == pytest.approx(1.0)
    mid = (PN + PM) / 2
    assert collusion_index(np.tile(mid, (T, 1)), PN[0], PM[0]) == pytest.approx(0.5)
    # only the last 20% count
    path = np.tile(PN, (T, 1))
    path[80:] = PM
    assert collusion_index(path, PN[0], PM[0]) == pytest.approx(1.0)
    path[79] = 100.0
    assert collusion_index(path, PN[0], PM[0]) == pytest.approx(1.0)
    # averages across firms
    asym = np.tile([PN[0], PM[0]], (T, 1))
    assert collusion_index(asym, PN[0], PM[0]) == pytest.approx(0.5)


def test_profit_gain():
    piN, piM = M.profits(PN)[0], M.profits(PM)[0]
    assert profit_gain(np.tile(M.profits(PM), (10, 1)), piN, piM) == pytest.approx(1.0)
