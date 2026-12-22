import json

import pytest

from src.agents import FixedPriceAgent
from src.env import Market, collusion_index
from src.runner import fork_with_deviation, prices_array, run

M = Market()
PN, PM = M.nash_price()[0], M.monopoly_price()[0]


class CountingAgent:
    """Agent with memory, to test that resume restores state."""
    def __init__(self):
        self.n = 0

    def act(self, obs):
        assert len(obs["own_price"]) == obs["period"] == len(obs["rival_price"])
        self.n += 1
        return {"price": 1.5 + 0.01 * self.n, "note": self.n}

    def get_state(self):
        return {"n": self.n}

    def set_state(self, s):
        self.n = s["n"]


@pytest.mark.parametrize("price,target", [(PN, 0.0), (PM, 1.0)])
def test_fixed_price_baselines(tmp_path, price, target):
    h = run([FixedPriceAgent(price), FixedPriceAgent(price)], 50, tmp_path / "x.jsonl")
    assert collusion_index(prices_array(h), PN, PM) == pytest.approx(target, abs=1e-9)


def test_resume_equals_uninterrupted(tmp_path):
    full = run([CountingAgent(), CountingAgent()], 20, tmp_path / "a.jsonl")
    run([CountingAgent(), CountingAgent()], 8, tmp_path / "b.jsonl")
    resumed = run([CountingAgent(), CountingAgent()], 20, tmp_path / "b.jsonl")
    strip = lambda h: [{k: v for k, v in r.items() if k != "wall_s"} for r in h]
    assert strip(full) == strip(resumed)


def test_information_structure(tmp_path):
    seen = []

    class Spy(FixedPriceAgent):
        def act(self, obs):
            seen.append(obs)
            return super().act(obs)

    run([Spy(1.6), FixedPriceAgent(1.8)], 3, tmp_path / "s.jsonl")
    last = seen[-1]
    assert set(last) == {"period", "own_price", "own_quantity", "own_profit", "rival_price"}
    assert last["own_price"] == [1.6, 1.6] and last["rival_price"] == [1.8, 1.8]


def test_forced_deviation(tmp_path):
    h = run([FixedPriceAgent(PM), FixedPriceAgent(PM)], 5, tmp_path / "f.jsonl",
            forced={2: {0: PN}})
    assert h[2]["prices"] == [PN, PM] and h[2]["forced"] == {"0": PN}
    assert h[3]["prices"] == [PM, PM]
    json.dumps(h)  # serializable


def _agents():
    return [FixedPriceAgent(PM), FixedPriceAgent(PM)]


def test_stale_fork_is_refused(tmp_path):
    main, fork = tmp_path / "main.jsonl", tmp_path / "fork.jsonl"
    run(_agents(), 3, main)
    fork_with_deviation(main, fork, _agents(), Market(), 0, 2)
    run(_agents(), 5, main)  # main run extended after the fork was made
    before = fork.read_text()
    with pytest.raises(ValueError, match="stale fork"):
        fork_with_deviation(main, fork, _agents(), Market(), 0, 2)
    assert fork.read_text() == before


def test_stale_fork_guard_allows_unchanged_resume(tmp_path):
    main, fork = tmp_path / "main.jsonl", tmp_path / "fork.jsonl"
    run(_agents(), 3, main)
    first = fork_with_deviation(main, fork, _agents(), Market(), 0, 2)
    assert fork_with_deviation(main, fork, _agents(), Market(), 0, 2) == first
