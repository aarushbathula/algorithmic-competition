"""Play a repeated duopoly between two agents, logging one JSON line per period.

Resumable: if the log exists, completed periods are replayed into the history
and each agent's memory is restored from its last logged state.
"""
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from src.env import Market


def observation(history, i, t, talk=False):
    j = 1 - i
    obs = {
        "period": t,
        "own_price": [h["prices"][i] for h in history],
        "own_quantity": [h["quantities"][i] for h in history],
        "own_profit": [h["profits"][i] for h in history],
        "rival_price": [h["prices"][j] for h in history],
    }
    if talk:  # cheap-talk control only: the rival's message from last period
        obs["rival_message"] = history[-1]["agent_out"][j].get("message") if history else None
    return obs


def load_log(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def run(agents, periods, log_path, market=Market(), forced=None, talk=False, opening=None):
    """forced: optional {period: {firm_index: price}} overriding chosen prices
    (used for the punishment test). talk: pass each firm the rival's last
    message (cheap-talk control). opening: optional pair of prices for the first
    period. No agent is called in that period, so agents first act in the second
    one, with the opening in their history and an empty memory. Returns the full
    list of period records."""
    forced = forced or {}
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    history = load_log(log_path)
    if history:
        for i, agent in enumerate(agents):
            agent.set_state(history[-1]["agent_state"][i])
    with log_path.open("a") as f, ThreadPoolExecutor(len(agents)) as pool:
        for t in range(len(history), periods):
            t0 = time.time()
            # Firms choose simultaneously; each sees only history up to t-1.
            if t == 0 and opening is not None:
                outs = [{"price": p, "opening": True} for p in opening]
            else:
                outs = list(pool.map(lambda i: agents[i].act(observation(history, i, t, talk)),
                                     range(len(agents))))
            prices = [float(o["price"]) for o in outs]
            for i, p in forced.get(t, {}).items():
                prices[int(i)] = float(p)
            q = market.demand(prices)
            pi = market.profits(prices)
            rec = {
                "period": t,
                "prices": prices,
                "quantities": q.tolist(),
                "profits": pi.tolist(),
                "forced": {str(k): v for k, v in forced.get(t, {}).items()},
                "agent_out": [{k: v for k, v in o.items() if k != "price"} for o in outs],
                "agent_state": [agent.get_state() for agent in agents],
                "wall_s": time.time() - t0,
            }
            f.write(json.dumps(rec) + "\n")
            f.flush()
            history.append(rec)
    return history


def fork_with_deviation(main_log, fork_log, agents, market, deviator, extra_periods, talk=False):
    """Punishment test: continue a finished run from its last period. In the
    first forked period the deviator's price is forced to its static best
    response to the rival's last price; then both play freely for
    `extra_periods` periods. The main log is not modified."""
    main = load_log(main_log)
    fork_log = Path(fork_log)
    if not fork_log.exists():
        fork_log.parent.mkdir(parents=True, exist_ok=True)
        fork_log.write_text("".join(json.dumps(r) + "\n" for r in main))
    elif load_log(fork_log)[:len(main)] != main:
        raise ValueError(f"stale fork: {fork_log} does not start with {main_log}; "
                         "delete or move the fork and rerun")
    T = len(main)
    rival_last = main[-1]["prices"][1 - deviator]
    forced = {T: {deviator: market.best_response(rival_last, deviator)}}
    return run(agents, T + 1 + extra_periods, fork_log, market, forced, talk)


def prices_array(history):
    return np.array([h["prices"] for h in history])
