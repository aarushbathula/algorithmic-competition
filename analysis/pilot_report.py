"""Pilot cost report and projection to the full design.

    python analysis/pilot_report.py results/runs/vllm/pilot --backend configs/backend_vllm.yaml

Reads the run logs and the cached call records (tokens, latency) and writes
<run dir>/pilot_report.json. Projections assume every Phase 2 call costs about
as much as a single-agent call at the same history length; that is a stated
approximation, to be checked against the first Phase 2 run.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

# Calls per period, and sequential LLM steps per period (analyst -> manager).
CELLS = {  # name: (calls_per_period, sequential_steps)
    "single_agent": (2, 1),
    "team_none_same": (2, 1), "team_none_diff": (2, 1),
    "team_full_same": (4, 2), "team_full_diff": (4, 2),
    "control_cheaptalk": (4, 2),
}
PHASE2 = [c for c in CELLS if c != "single_agent"]


def load(run_dir, cache_dir):
    calls, periods = [], []
    for log in sorted(Path(run_dir).glob("seed*.jsonl")):
        for line in log.read_text().splitlines():
            r = json.loads(line)
            periods.append({"t": r["period"], "wall_s": r["wall_s"],
                            "fallback": sum(o.get("fallback", False) for o in r["agent_out"])})
            for o in r["agent_out"]:
                keys = o.get("analyst_calls", []) + o["calls"]
                for i, key in enumerate(keys):
                    c = json.loads((Path(cache_dir) / key[:2] / f"{key}.json").read_text())
                    calls.append({"t": r["period"], "retry": i > len(o.get("analyst_calls", [])), "latency_s": c["latency_s"],
                                  "in": c["usage"]["input_tokens"],
                                  "out": c["usage"]["output_tokens"]})
    return calls, periods


def cell_design(cell):
    """(runs, periods) for a cell: its own config overrides configs/base.yaml."""
    cfg = yaml.safe_load(Path("configs/base.yaml").read_text())
    cfg.update(yaml.safe_load(Path(f"configs/{cell}.yaml").read_text()))
    return len(cfg["seeds"]), cfg["periods"]


def project(fit_in, mean_out, fit_wall, window, extra_periods):
    """Totals for each cell, from linear fits in history length h = min(t, window)."""
    res = {}
    for cell, (cpp, steps) in CELLS.items():
        runs, periods = cell_design(cell)
        T = np.arange(periods + extra_periods)
        h = np.minimum(T, window)
        tok_in = np.polyval(fit_in, h).sum()
        wall = np.polyval(fit_wall, h).sum()
        res[cell] = {"runs": runs, "periods": len(T), "calls": runs * cpp * len(T),
                     "input_tokens": runs * cpp * tok_in,
                     "output_tokens": runs * cpp * len(T) * mean_out,
                     "sequential_hours": runs * steps * wall / 3600}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--backend", required=True)
    ap.add_argument("--cache", default="results/cache")
    args = ap.parse_args()
    backend = yaml.safe_load(Path(args.backend).read_text())
    base = yaml.safe_load(Path("configs/base.yaml").read_text())

    calls, periods = load(args.run_dir, args.cache)
    if not calls:
        raise SystemExit("no calls found")
    t = np.array([c["t"] for c in calls], float)
    h = np.minimum(t, base["history_shown"])
    tin = np.array([c["in"] for c in calls], float)
    tout = np.array([c["out"] for c in calls], float)
    pt = np.minimum(np.array([p["t"] for p in periods], float), base["history_shown"])
    wall = np.array([p["wall_s"] for p in periods], float)
    fit_in, fit_wall = np.polyfit(h, tin, 1), np.polyfit(pt, wall, 1)

    proj = project(fit_in, tout.mean(), fit_wall, base["history_shown"],
                   base["punishment"]["extra_periods"] + 1)
    p1 = proj["single_agent"]
    p2 = {k: sum(proj[c][k] for c in PHASE2) for k in proj["single_agent"] if k != "periods"}

    report = {
        "pilot": {
            "periods": len(periods), "calls": len(calls),
            "retries": int(sum(c["retry"] for c in calls)),
            "fallbacks": int(sum(p["fallback"] for p in periods)),
            "input_tokens_per_call_mean": tin.mean(), "output_tokens_per_call_mean": tout.mean(),
            "input_tokens_fit": {"intercept": fit_in[1], "per_history_row": fit_in[0]},
            "wall_s_per_period_mean": wall.mean(),
            "wall_s_fit": {"intercept": fit_wall[1], "per_history_row": fit_wall[0]},
            "latency_s_per_call_mean": float(np.mean([c["latency_s"] for c in calls])),
        },
        "projection_phase1_single_agent": p1,
        "projection_phase2_all_cells": p2,
        "projection_by_cell": proj,
        "notes": [
            "Periods include the punishment fork (extra_periods + the deviation period).",
            "sequential_hours = wall time if every run ran one after another; running all "
            "runs at once divides this by up to the number of concurrent runs, depending "
            "on how well the server batches. Real GPU time lies between the two.",
            "Phase 2 calls are approximated by single-agent calls at the same history "
            "length; memos make real prompts somewhat longer.",
        ],
    }
    rate = backend.get("gpu_usd_per_hour")
    if rate:
        for name, p in [("phase1", p1), ("phase2", p2)]:
            runs = p["runs"]
            report[f"gpu_usd_{name}"] = {"all_sequential": p["sequential_hours"] * rate,
                                         f"all_{runs}_parallel_ideal":
                                         p["sequential_hours"] * rate / runs}
    prices = backend.get("usd_per_mtok", {}).get("x", {})
    if prices.get("input") is not None:
        for name, p in [("phase1", p1), ("phase2", p2)]:
            report[f"api_usd_{name}_model_x"] = (p["input_tokens"] * prices["input"]
                                                 + p["output_tokens"] * prices["output"]) / 1e6
    out = Path(args.run_dir) / "pilot_report.json"
    out.write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(report, indent=2, default=lambda x: round(float(x), 4)))


if __name__ == "__main__":
    main()
