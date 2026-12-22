"""Pre-registered analysis of the opening-price experiment.

    python analysis/opening_experiment.py

Written and committed before any run of the experiment. Rules: PREREGISTRATION.md,
amendment of 2026-12-22. Writes opening_experiment.json next to the run folders.
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from src.env import Market, collusion_index, profit_gain  # noqa: E402
from src.runner import load_log  # noqa: E402

RUNS = REPO / "results/runs/vllm"
CELLS = ("open_low_none", "open_low_full", "open_high_none", "open_high_full")
OPENING = {"low": 1.45, "high": 2.25}
SEEDS, PERIODS, LAST = range(200, 300), 60, 20
MAX_FALLBACK = 0.05
SESOI = 0.10
DRAWS = 10_000

# Weights on (low_none, low_full, high_none, high_full).
MEMO = np.array([-1, 1, -1, 1]) / 2
CONTRASTS = {
    "memo_effect": MEMO,                                       # primary
    "opening_effect": np.array([-1, -1, 1, 1]) / 2,            # secondary
    "interaction": np.array([1, -1, -1, 1]),                   # secondary
    "memo_effect_low_opening": np.array([-1, 1, 0, 0]),        # exploratory
    "memo_effect_high_opening": np.array([0, 0, -1, 1]),       # exploratory
}


def measure(history, opening):
    """One row per run. Checks that the run is complete and opened as designed."""
    assert [r["period"] for r in history] == list(range(PERIODS))
    assert history[0]["prices"] == [opening, opening]
    assert all(o.get("opening") for o in history[0]["agent_out"])
    assert not any(r["forced"] for r in history)
    m = Market()
    pn, pm = m.nash_price()[0], m.monopoly_price()[0]
    pi_n, pi_m = m.profits([pn, pn])[0], m.profits([pm, pm])[0]
    prices = np.array([r["prices"] for r in history])
    profits = np.array([r["profits"] for r in history])
    free = history[1:]
    fallback = np.mean([any(o["fallback"] for o in r["agent_out"]) for r in free])
    return {"price": prices[-LAST:].mean(),
            "price_period_2": prices[1].mean(),
            "price_delta": collusion_index(prices, pn, pm, LAST / PERIODS),
            "profit_gain": profit_gain(profits, pi_n, pi_m, LAST / PERIODS),
            "change_rate": (np.abs(np.diff(prices[1:], axis=0)) > 1e-9).mean(),
            "fallback_share": fallback, "eligible": bool(fallback <= MAX_FALLBACK)}


def complete_seeds(runs=RUNS):
    """Seeds from 200 upwards until the first one unfinished in any cell, so a
    shortfall cannot select on which runs happened to finish."""
    done = []
    for s in SEEDS:
        if any(len(load_log(runs / c / f"seed{s}.jsonl")) != PERIODS for c in CELLS):
            break
        done.append(s)
    return done


def contrast(cells, weights, level=0.95, seed=0):
    """Weighted sum of cell means, percentile bootstrap over runs within cells."""
    rng = np.random.default_rng(seed)
    est = sum(w * c.mean() for w, c in zip(weights, cells))
    boot = sum(w * c[rng.integers(0, len(c), (DRAWS, len(c)))].mean(1)
               for w, c in zip(weights, cells))
    tail = 100 * (1 - level) / 2
    lo, hi = np.percentile(boot, [tail, 100 - tail])
    return {"estimate": float(est), "ci": [float(lo), float(hi)], "level": level}


def permutation_p(cells, seed=1):
    """Two-sided test of the memo effect; memo labels permuted within each opening."""
    rng = np.random.default_rng(seed)
    observed = abs(sum(w * c.mean() for w, c in zip(MEMO, cells)))
    null = np.zeros(DRAWS)
    for none, full in (cells[:2], cells[2:]):
        pooled = rng.permuted(np.tile(np.r_[none, full], (DRAWS, 1)), axis=1)
        null += (pooled[:, len(none):].mean(1) - pooled[:, :len(none)].mean(1)) / 2
    return float((1 + (np.abs(null) >= observed - 1e-12).sum()) / (DRAWS + 1))


def verdict(lo, hi):
    if lo > 0:
        return "memos raise prices" + (", by less than the smallest effect of interest"
                                       if hi < SESOI else "")
    if hi < 0:
        return "memos lower prices" + (", by less than the smallest effect of interest"
                                       if lo > -SESOI else "")
    return "no meaningful effect" if -SESOI < lo and hi < SESOI else "inconclusive"


def analyse(rows):
    """rows: {cell: [measure(...), ...]}"""
    def cells(metric, eligible_only=True):
        return [np.array([r[metric] for r in rows[c] if r["eligible"] or not eligible_only])
                for c in CELLS]

    price = cells("price")
    primary = contrast(price, MEMO)
    primary |= {"permutation_p": permutation_p(price), "verdict": verdict(*primary["ci"])}
    return {
        "runs": {c: len(rows[c]) for c in CELLS},
        "excluded": {c: [r for r in rows[c] if not r["eligible"]] for c in CELLS},
        "mean_price": {c: float(p.mean()) for c, p in zip(CELLS, price)},
        "sd_price": {c: float(p.std(ddof=1)) for c, p in zip(CELLS, price)},
        "primary": primary,
        # two secondary contrasts, Bonferroni: 97.5% intervals
        "secondary": {k: contrast(price, CONTRASTS[k], level=0.975)
                      for k in ("opening_effect", "interaction")},
        "exploratory": {
            **{k: contrast(price, CONTRASTS[k])
               for k in ("memo_effect_low_opening", "memo_effect_high_opening")},
            **{f"memo_effect_on_{m}": contrast(cells(m), MEMO)
               for m in ("price_period_2", "price_delta", "profit_gain", "change_rate")}},
        "sensitivity_no_exclusions": contrast(cells("price", False), MEMO),
    }


def main():
    seeds = complete_seeds()
    if len(seeds) < 2:
        raise SystemExit("no complete set of runs yet")
    rows = {c: [measure(load_log(RUNS / c / f"seed{s}.jsonl"), OPENING[c.split("_")[1]])
                for s in seeds] for c in CELLS}
    result = {"seeds": [seeds[0], seeds[-1]], "shortfall": len(SEEDS) - len(seeds), **analyse(rows)}
    if result["shortfall"]:
        print(f"WARNING: {result['shortfall']} of {len(SEEDS)} planned seeds per cell are missing")
    text = json.dumps(result, indent=2)
    (RUNS / "opening_experiment.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
