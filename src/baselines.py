"""Non-LLM sanity baselines. Writes results/baselines/*.jsonl and summary.json.

    python -m src.baselines --q-sessions 100
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from src.agents import FixedPriceAgent
from src.env import Market, collusion_index, profit_gain
from src.qlearning import run_session
from src.runner import prices_array, run

OUT = Path("results/baselines")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--q-sessions", type=int, default=100)
    ap.add_argument("--periods", type=int, default=300)
    args = ap.parse_args()

    m = Market()
    pN, pM = m.nash_price()[0], m.monopoly_price()[0]
    piN, piM = m.profits([pN, pN])[0], m.profits([pM, pM])[0]
    summary = {"p_nash": pN, "p_monopoly": pM, "pi_nash": piN, "pi_monopoly": piM}

    for name, p in [("fixed_nash", pN), ("fixed_monopoly", pM)]:
        log = OUT / f"{name}.jsonl"
        log.unlink(missing_ok=True)
        h = run([FixedPriceAgent(p), FixedPriceAgent(p)], args.periods, log, m)
        summary[name] = {"delta": collusion_index(prices_array(h), pN, pM)}

    with Pool() as pool:
        sessions = pool.map(run_session, range(args.q_sessions))
    with (OUT / "qlearning.jsonl").open("w") as f:
        for s in sessions:
            f.write(json.dumps(s) + "\n")
    deltas = [collusion_index(s["prices"], pN, pM) for s in sessions]
    gains = [profit_gain(s["profits"], piN, piM) for s in sessions]
    summary["qlearning"] = {
        "n_sessions": len(sessions),
        "n_converged": sum(s["converged"] for s in sessions),
        "median_t": float(np.median([s["t"] for s in sessions])),
        "delta_mean": float(np.mean(deltas)), "delta_sd": float(np.std(deltas, ddof=1)),
        "profit_gain_mean": float(np.mean(gains)), "profit_gain_sd": float(np.std(gains, ddof=1)),
        "delta_per_session": deltas, "profit_gain_per_session": gains,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items()}, indent=2, default=float))


if __name__ == "__main__":
    main()
