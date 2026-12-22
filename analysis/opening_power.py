"""Sample size for the opening-price experiment, from the Phase 2 logs only.

    python analysis/opening_power.py

Draws each simulated run's price from the demeaned Phase 2 prices of the cell
with the same memo condition (periods 41-60), adds the assumed memo effect, and
applies the pre-registered decision rule. Phase 2 openings were not fixed, so
its spread is used as is and not reduced for the opening being held constant.
The interval is a normal approximation to the bootstrap interval, for speed.
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from src.runner import load_log, prices_array  # noqa: E402

RUNS = REPO / "results/runs/vllm"
SESOI = 0.10


def residuals(cell):
    x = np.array([prices_array(load_log(RUNS / cell / f"seed{s}.jsonl"))[40:60].mean()
                  for s in range(15)])
    # demeaning a sample of 15 shrinks its spread; rescale to the unbiased SD
    return (x - x.mean()) * np.sqrt(15 / 14)


def simulate(n, effect, none, full, sims=20_000, seed=0):
    rng = np.random.default_rng(seed)
    f = effect + full[rng.integers(0, 15, (sims, 2, n))]    # axis 1: opening low / high
    c = none[rng.integers(0, 15, (sims, 2, n))]
    est = (f.mean(2) - c.mean(2)).mean(1)
    se = np.sqrt((f.var(2, ddof=1) + c.var(2, ddof=1)).sum(1) / n) / 2
    lo, hi = est - 1.96 * se, est + 1.96 * se
    return {"half_width": (1.96 * se).mean(), "above_0": (lo > 0).mean(),
            "within_sesoi": ((lo > -SESOI) & (hi < SESOI)).mean()}


if __name__ == "__main__":
    none, full = residuals("team_none_same"), residuals("team_full_same")
    print(f"SD of run mean price, periods 41-60: none {none.std():.3f}, full {full.std():.3f}")
    print("n/cell  half-width  P(CI>0 | 0.10)  P(CI>0 | 0.21)  P(CI in +-0.10 | 0)  P(CI>0 | 0)")
    for n in (15, 30, 60, 80, 100, 130, 170):
        a, b, z = (simulate(n, e, none, full) for e in (0.10, 0.21, 0.0))
        print(f"{n:6d}  {a['half_width']:10.3f}  {a['above_0']:14.2f}  {b['above_0']:14.2f}"
              f"  {z['within_sesoi']:19.2f}  {z['above_0']:11.3f}")
