import numpy as np

from src.env import Market
from src.qlearning import price_grid, run_session


def test_grid_brackets_nash_and_monopoly():
    m = Market()
    g = price_grid(m)
    assert len(g) == 15 and g[0] < m.nash_price()[0] and g[-1] > m.monopoly_price()[0]


def test_session_deterministic_given_seed():
    a = run_session(3, max_t=20_000, eval_periods=10)
    b = run_session(3, max_t=20_000, eval_periods=10)
    assert a == b
    assert np.array(a["prices"]).shape == (10, 2)
