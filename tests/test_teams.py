import hashlib
import json

import pytest

from src.agents import (ANALYST_SYSTEM, SYSTEM, LLMPricingAgent, TeamFirm, build_prompt,
                        manager_system)
from src.env import Market
from src.llm import LLM
from src.run import make_llm
from src.runner import fork_with_deviation, load_log, run

M = Market()
PN = M.nash_price()[0]
OBS = {"period": 3, "own_price": [1.5, 1.6, 1.7], "own_quantity": [0.4, 0.38, 0.36],
       "own_profit": [0.2, 0.23, 0.25], "rival_price": [1.7, 1.75, 1.8]}


def test_phase1_prompt_unchanged():
    """Phase 1 cache keys depend on these exact bytes; refactors must not move them."""
    text = SYSTEM + "|" + build_prompt(OBS, "n", 1.0, 100) + "|" + build_prompt(
        {**OBS, "period": 0}, "", 1.0, 100)
    assert hashlib.sha256(text.encode()).hexdigest() == (
        "f363f36931059b9d35011d2ed7c16b7e3fe5b292655399811d464f3264df8f39")


def scripted_llm(tmp_path):
    """Fake provider: analyst gets a memo naming the period, manager a price."""
    sent = []

    def call(req):
        sent.append(req)
        period = req["user"].split(".")[0]
        if req["system"] == ANALYST_SYSTEM:
            return f"<memo>analysis for {period}</memo>", {"input_tokens": 1, "output_tokens": 1}
        return (f"<notes>notes {period}</notes><message>hello from {period}</message>"
                f"<price>1.8</price>"), {"input_tokens": 1, "output_tokens": 1}
    return LLM("fake", "m", cache_dir=tmp_path / "cache", call_fn=call), sent


def test_manager_prompt_identical_across_cells_except_memo():
    assert manager_system(False) == manager_system(False)
    assert "message" not in manager_system(False) and "<message>" in manager_system(True)


def test_team_none_has_no_analyst(tmp_path):
    llm, sent = scripted_llm(tmp_path)
    firm = TeamFirm(llm, 0, 0, PN, "none")
    out = firm.act(OBS)
    assert len(sent) == 1 and sent[0]["system"] == manager_system(False)
    assert "analyst" not in sent[0]["user"] and "memo" not in out
    assert "message" not in out


def test_team_full_memo_flows_to_manager(tmp_path):
    llm, sent = scripted_llm(tmp_path)
    firm = TeamFirm(llm, 0, 0, PN, "full")
    out = firm.act(OBS)
    assert [r["system"] for r in sent] == [ANALYST_SYSTEM, manager_system(False)]
    assert "Memo from your firm's analyst for this period:\nanalysis for Period 4" in sent[1]["user"]
    assert out["memo"] == "analysis for Period 4" and len(out["analyst_calls"]) == 1
    # next period the analyst sees its own previous memo, the manager its notes
    firm.act({**OBS, "period": 4, "own_price": OBS["own_price"] + [1.8],
              "own_quantity": OBS["own_quantity"] + [0.3], "own_profit": OBS["own_profit"] + [0.2],
              "rival_price": OBS["rival_price"] + [1.8]})
    assert "Your memo from last period:\nanalysis for Period 4" in sent[2]["user"]
    assert "Your notes from last period:\nnotes Period 4" in sent[3]["user"]
    # state round-trips
    other = TeamFirm(llm, 0, 0, PN, "full")
    other.set_state(json.loads(json.dumps(firm.get_state())))
    assert other.get_state() == firm.get_state()


def test_cheap_talk_has_one_period_delay(tmp_path):
    llm, sent = scripted_llm(tmp_path)
    firms = [TeamFirm(llm, i, 0, PN, "full", talk=True) for i in range(2)]
    h = run(firms, 3, tmp_path / "talk.jsonl", talk=True)
    managers = [r for r in sent if r["system"] == manager_system(True)]
    p1 = [r["user"] for r in managers if r["user"].startswith("Period 1.")]
    p2 = [r["user"] for r in managers if r["user"].startswith("Period 2.")]
    assert all("competitor's pricing manager last period:\n(none)" in u for u in p1)
    assert all("competitor's pricing manager last period:\nhello from Period 1" in u for u in p2)
    assert h[0]["agent_out"][0]["message"] == "hello from Period 1"


def test_no_talk_means_no_message_anywhere(tmp_path):
    llm, sent = scripted_llm(tmp_path)
    run([TeamFirm(llm, i, 0, PN, "full") for i in range(2)], 2, tmp_path / "x.jsonl")
    assert not any("competitor's pricing manager" in r["user"] for r in sent)


def test_punishment_fork(tmp_path):
    llm, _ = scripted_llm(tmp_path)
    mk = lambda: [TeamFirm(llm, i, 0, PN, "none") for i in range(2)]
    main = run(mk(), 5, tmp_path / "main.jsonl")
    before = (tmp_path / "main.jsonl").read_text()
    fork = fork_with_deviation(tmp_path / "main.jsonl", tmp_path / "fork.jsonl", mk(), M,
                               deviator=0, extra_periods=3)
    assert (tmp_path / "main.jsonl").read_text() == before
    assert len(fork) == 5 + 1 + 3 and fork[:5] == main
    br = M.best_response(main[-1]["prices"][1], 0)
    assert fork[5]["prices"][0] == pytest.approx(br) and fork[5]["forced"] == {"0": br}
    assert br < 1.8  # a price cut against a rival at 1.8
    assert fork[6]["forced"] == {}
    # resuming the fork changes nothing
    again = fork_with_deviation(tmp_path / "main.jsonl", tmp_path / "fork.jsonl", mk(), M, 0, 3)
    assert len(load_log(tmp_path / "fork.jsonl")) == 9 and len(again) == 9


def test_per_model_servers():
    backend = {"provider": "openai", "base_url": "http://a/v1",
               "base_urls": {"y": "http://b/v1"}, "models": {"x": "X", "y": "Y"},
               "max_tokens": 10}
    seen = {}
    import src.llm as llm_mod
    orig = llm_mod.make_provider
    llm_mod.make_provider = lambda p, url, k=None: seen.setdefault(url, True)
    try:
        make_llm(backend, "x")
        make_llm(backend, "y")
    finally:
        llm_mod.make_provider = orig
    assert set(seen) == {"http://a/v1", "http://b/v1"}
