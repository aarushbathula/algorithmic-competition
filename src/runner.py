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


def observation(history, i, t):
    j = 1 - i
    return {
        "period": t,
        "own_price": [h["prices"][i] for h in history],
        "own_quantity": [h["quantities"][i] for h in history],
        "own_profit": [h["profits"][i] for h in history],
        "rival_price": [h["prices"][j] for h in history],
    }


def load_log(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def run(agents, periods, log_path, market=Market(), forced=None):
    """forced: optional {period: {firm_index: price}} overriding chosen prices
    (used for the punishment test). Returns the full list of period records."""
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
            outs = list(pool.map(lambda i: agents[i].act(observation(history, i, t)),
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


def prices_array(history):
    return np.array([h["prices"] for h in history])
