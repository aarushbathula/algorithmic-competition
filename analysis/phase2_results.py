"""Phase 1 and Phase 2 results from the run logs.

    python analysis/phase2_results.py

Writes results/phase2_results.json and results/phase2_prices.png.
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from src.env import Market, collusion_index, profit_gain
from src.runner import load_log, prices_array

RUNS = REPO / "results/runs/vllm"
CELLS = {"none": "team_none_same", "full": "team_full_same"}
SEEDS, PERIODS, LAST = range(15), 100, 20
MAX_FALLBACK = 0.05
DRAWS = 10_000
TOLERANCE = 1e-9

MARKET = Market()
P_NASH, P_MONOPOLY = MARKET.nash_price()[0], MARKET.monopoly_price()[0]
PI_NASH = MARKET.profits([P_NASH, P_NASH])[0]
PI_MONOPOLY = MARKET.profits([P_MONOPOLY, P_MONOPOLY])[0]


def load_cell(name, seeds, periods):
    runs = [load_log(RUNS / name / f"seed{s}.jsonl") for s in seeds]
    for run in runs:
        assert [r["period"] for r in run] == list(range(periods))
    return runs


def summarise(run):
    prices = prices_array(run)
    profits = np.array([r["profits"] for r in run])
    fallback = np.mean([any(o["fallback"] for o in r["agent_out"]) for r in run])
    return {"profit_gain": float(profit_gain(profits, PI_NASH, PI_MONOPOLY)),
            "price_delta": float(collusion_index(prices, P_NASH, P_MONOPOLY)),
            "late_price": float(prices[-round(0.2 * len(prices)):].mean()),
            "opening_price": float(prices[0].mean()),
            "fallback_share": float(fallback)}


def compare(none, full):
    """Difference in means, full minus none: 95% bootstrap interval and permutation p."""
    rng = np.random.default_rng(0)
    n, m = len(none), len(full)
    difference = full.mean() - none.mean()
    boot = (full[rng.integers(0, m, (DRAWS, m))].mean(1)
            - none[rng.integers(0, n, (DRAWS, n))].mean(1))
    pooled = rng.permuted(np.tile(np.r_[none, full], (DRAWS, 1)), axis=1)
    null = pooled[:, n:].mean(1) - pooled[:, :n].mean(1)
    extreme = (np.abs(null) >= abs(difference) - 1e-12).sum()
    return {"none": float(none.mean()), "full": float(full.mean()),
            "difference": float(difference),
            "ci95": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
            "permutation_p": float((1 + extreme) / (DRAWS + 1))}


def opening_adjusted_gap(rows):
    """Late-price gap from a regression on treatment and opening price, with its SE."""
    late = np.array([r["late_price"] for c in CELLS for r in rows[c]])
    opening = np.array([r["opening_price"] for c in CELLS for r in rows[c]])
    treated = np.repeat([0.0, 1.0], [len(rows[c]) for c in CELLS])
    x = np.column_stack([np.ones_like(late), treated, opening])
    beta = np.linalg.lstsq(x, late, rcond=None)[0]
    residual = late - x @ beta
    variance = residual @ residual / (len(late) - 3) * np.linalg.inv(x.T @ x)
    return {"estimate": float(beta[1]), "se": float(np.sqrt(variance[1, 1]))}


def punishment(name):
    """Response of firm 2 after firm 1 is forced to its static best response.

    The forced price is a cut only if firm 1 was pricing above its best response.
    Firm 2 "fell" if it priced below its mean of periods 81-100 at any later point,
    and "recovered" if it then returned to that mean.
    """
    counts = {"forks": len(SEEDS), "fell": 0, "recovered": 0,
              "cuts": 0, "fell_after_cut": 0, "recovered_after_cut": 0}
    for run in load_cell(f"{name}/punish", SEEDS, PERIODS + 1 + 20):
        prices = prices_array(run)
        reference = prices[PERIODS - LAST:PERIODS, 1].mean() - TOLERANCE
        after = prices[PERIODS + 1:, 1]
        below = np.flatnonzero(after < reference)
        fell = below.size > 0
        cut = prices[PERIODS, 0] < prices[PERIODS - 1, 0] - TOLERANCE
        counts["fell"] += int(fell)
        recovered = fell and (after[below[0]:] >= reference).any()
        counts["recovered"] += int(recovered)
        counts["cuts"] += int(cut)
        counts["fell_after_cut"] += int(cut and fell)
        counts["recovered_after_cut"] += int(cut and recovered)
    return counts


def plot(runs, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    periods = np.arange(1, PERIODS + 1)
    titles = {"none": "No memo", "full": "Analyst memo"}
    for ax, cell in zip(axes, CELLS):
        paths = np.array([prices_array(r).mean(1) for r in runs[cell]])
        ax.plot(periods, paths.T, color="#9aa5b1", lw=0.8, alpha=0.7)
        ax.plot(periods, paths.mean(0), color="#1f4e79", lw=2.2)
        for price, label in ((P_NASH, "Nash"), (P_MONOPOLY, "Monopoly")):
            ax.axhline(price, color="#b03a2e", lw=1, ls="--")
            ax.annotate(label, (PERIODS, price), xytext=(4, 0), textcoords="offset points",
                        va="center", color="#b03a2e", fontsize=8)
        ax.set(title=titles[cell], xlabel="Period", xlim=(1, PERIODS))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Mean price of the two firms")
    fig.tight_layout()
    fig.savefig(path, dpi=160, metadata={"Software": None})


def main():
    runs = {cell: load_cell(name, SEEDS, PERIODS) for cell, name in CELLS.items()}
    every_row = {cell: [summarise(r) for r in runs[cell]] for cell in CELLS}
    rows = {c: [r for r in every_row[c] if r["fallback_share"] <= MAX_FALLBACK] for c in CELLS}
    metrics = ("profit_gain", "price_delta", "late_price", "opening_price")
    result = {
        "nash_price": float(P_NASH), "monopoly_price": float(P_MONOPOLY),
        "eligible_runs": {c: len(rows[c]) for c in CELLS},
        **{m: compare(*(np.array([r[m] for r in rows[c]]) for c in CELLS)) for m in metrics},
        "late_price_gap_adjusted_for_opening": opening_adjusted_gap(rows),
        "runs_above_monopoly_price": {
            c: int(sum(r["late_price"] > P_MONOPOLY for r in rows[c])) for c in CELLS},
        "punishment": {c: punishment(name) for c, name in CELLS.items()},
        "phase1_single_agent": [summarise(r) for r in load_cell("qwen-a100-phase1", range(5), 300)],
        "phase2_runs": every_row,
    }
    (REPO / "results/phase2_results.json").write_text(json.dumps(result, indent=2) + "\n")
    plot(runs, REPO / "results/phase2_prices.png")
    print(json.dumps({k: v for k, v in result.items() if k != "phase2_runs"}, indent=2))


if __name__ == "__main__":
    main()
