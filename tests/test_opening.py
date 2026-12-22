import json
from pathlib import Path

import numpy as np
import pytest
import yaml

import analysis.opening_experiment as oe
from src.agents import TeamFirm
from src.llm import LLM
from src.runner import run


def team(tmp_path, communication, prompts):
    def reply(req):
        prompts.append(req)
        text = "<memo>hold</memo>" if "analyst of a firm" in req["system"] else \
            "<notes>n</notes><price>1.70</price>"
        return text, {}
    llm = LLM("fake", "m", cache_dir=tmp_path / "cache", call_fn=reply)
    return [TeamFirm(llm, i, 200, 1.47, communication) for i in range(2)]


@pytest.mark.parametrize("communication,calls", [("none", 2), ("full", 4)])
def test_opening_is_fixed_and_agents_first_act_in_period_2(tmp_path, communication, calls):
    prompts = []
    h = run(team(tmp_path, communication, prompts), 2, tmp_path / "x.jsonl", opening=[2.25, 2.25])
    assert h[0]["prices"] == [2.25, 2.25] and h[1]["prices"] == [1.7, 1.7]
    assert len(prompts) == calls
    for p in prompts:
        assert p["user"].startswith("Period 2.") and "1 | 2.25 |" in p["user"]
        assert "from last period:\n(none)" in p["user"]


def test_resume_after_opening(tmp_path):
    full = run(team(tmp_path, "full", []), 5, tmp_path / "a.jsonl", opening=[1.45, 1.45])
    for n in (1, 5):
        resumed = run(team(tmp_path, "full", []), n, tmp_path / "b.jsonl", opening=[1.45, 1.45])
    assert [r["prices"] for r in resumed] == [r["prices"] for r in full]
    assert resumed[-1]["agent_state"] == full[-1]["agent_state"]


def test_configs_match_the_analysis():
    for cell in oe.CELLS:
        cfg = yaml.safe_load(Path(f"configs/{cell}.yaml").read_text())
        _, opening, memo = cell.split("_")
        assert cfg["name"] == cell and cfg["opening_prices"] == [oe.OPENING[opening]] * 2
        assert cfg["seeds"] == list(oe.SEEDS) and cfg["periods"] == oe.PERIODS
        assert round(cfg["delta_window"] * cfg["periods"]) == oe.LAST
        assert [f["communication"] for f in cfg["firms"]] == [memo, memo]


def fake_rows(memo, opening, interaction=0.0, n=100, sd=0.3):
    rng = np.random.default_rng(3)
    rows = {}
    for c in oe.CELLS:
        hi, full = "high" in c, "full" in c
        mu = 1.5 + memo * full + opening * hi + interaction * full * hi
        rows[c] = [{k: float(x) for k in ("price", "price_period_2", "price_delta", "profit_gain",
                                          "change_rate")} | {"eligible": True}
                   for x in rng.normal(mu, sd, n)]
    return rows


def test_analysis_recovers_known_effects():
    r = oe.analyse(fake_rows(memo=0.3, opening=0.5))
    assert r["primary"]["estimate"] == pytest.approx(0.3, abs=0.1)
    assert r["primary"]["verdict"] == "memos raise prices" and r["primary"]["permutation_p"] < 0.001
    assert r["secondary"]["opening_effect"]["estimate"] == pytest.approx(0.5, abs=0.1)
    r = oe.analyse(fake_rows(memo=0.0, opening=0.5, interaction=0.4))
    assert r["primary"]["estimate"] == pytest.approx(0.2, abs=0.1)  # average over openings
    assert r["secondary"]["interaction"]["estimate"] == pytest.approx(0.4, abs=0.2)


def test_verdicts():
    assert oe.verdict(0.05, 0.2) == "memos raise prices"
    assert "less than" in oe.verdict(0.02, 0.08)
    assert oe.verdict(-0.2, -0.05) == "memos lower prices"
    assert oe.verdict(-0.05, 0.05) == "no meaningful effect"
    assert oe.verdict(-0.05, 0.15) == "inconclusive"


def test_ineligible_runs_are_excluded_from_the_primary_only():
    rows = fake_rows(memo=0.0, opening=0.0)
    rows["open_low_full"][0] |= {"price": 90.0, "eligible": False}
    r = oe.analyse(rows)
    assert len(r["excluded"]["open_low_full"]) == 1
    assert abs(r["primary"]["estimate"]) < 0.1 < r["sensitivity_no_exclusions"]["estimate"]


def test_shortfall_keeps_only_the_leading_complete_seeds(tmp_path):
    for c in oe.CELLS:
        (tmp_path / c).mkdir()
        for s in (200, 201, 203):
            (tmp_path / c / f"seed{s}.jsonl").write_text("{}\n" * oe.PERIODS)
    assert oe.complete_seeds(tmp_path) == [200, 201]


def test_measure_reads_a_real_log(tmp_path):
    h = run(team(tmp_path, "full", []), oe.PERIODS, tmp_path / "x.jsonl", opening=[1.45, 1.45])
    m = oe.measure(json.loads(json.dumps(h)), 1.45)
    assert m["price"] == pytest.approx(1.7) and m["change_rate"] == 0 and m["eligible"]
    with pytest.raises(AssertionError):
        oe.measure(h, 2.25)
