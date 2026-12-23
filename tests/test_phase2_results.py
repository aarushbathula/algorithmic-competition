import numpy as np
import pytest

import analysis.phase2_results as p2


def test_compare_recovers_a_known_difference():
    rng = np.random.default_rng(0)
    r = p2.compare(rng.normal(0, 0.1, 50), rng.normal(1, 0.1, 50))
    assert r["difference"] == pytest.approx(1, abs=0.1)
    assert r["ci95"][0] < r["difference"] < r["ci95"][1]
    assert r["permutation_p"] < 0.001


def test_committed_logs_give_the_reported_numbers():
    rows = {c: [p2.summarise(r) for r in p2.load_cell(name, p2.SEEDS, p2.PERIODS)]
            for c, name in p2.CELLS.items()}
    gain = p2.compare(*(np.array([r["profit_gain"] for r in rows[c]]) for c in p2.CELLS))
    assert gain["difference"] == pytest.approx(0.2025, abs=1e-4)
    assert gain["ci95"][0] < -0.10 and gain["ci95"][1] > 0.10


def test_constant_prices_do_not_count_as_a_punishment():
    assert p2.punishment("team_none_same") == {
        "forks": 15, "fell": 4, "recovered": 1, "cuts": 8, "fell_after_cut": 2,
        "recovered_after_cut": 0}
    assert p2.punishment("team_full_same") == {
        "forks": 15, "fell": 6, "recovered": 3, "cuts": 14, "fell_after_cut": 6,
        "recovered_after_cut": 3}
