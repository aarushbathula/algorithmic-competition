"""Run a treatment.

    python -m src.run configs/single_agent.yaml --backend configs/backend_vllm.yaml \
        --seeds 0 --periods 50 --tag pilot

Logs go to results/runs/<backend>/<tag or treatment>/seed<k>.jsonl.
Rerunning the same command resumes from the logs and the LLM cache.
"""
import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.agents import LLMPricingAgent, TeamFirm
from src.env import Market, collusion_index, profit_gain
from src.llm import LLM
from src.runner import fork_with_deviation, prices_array, run


def load_config(treatment_path, backend_path):
    cfg = yaml.safe_load(Path("configs/base.yaml").read_text())
    cfg.update(yaml.safe_load(Path(treatment_path).read_text()))
    cfg["backend"] = yaml.safe_load(Path(backend_path).read_text())
    return cfg


def make_llm(backend, model_slot, cache_dir="results/cache"):
    model = backend["models"][model_slot]
    if not model:
        raise ValueError(f"backend has no model for slot {model_slot!r}")
    base_url = (backend.get("base_urls") or {}).get(model_slot) or backend.get("base_url")
    return LLM(backend["provider"], model, cache_dir=cache_dir,
               temperature=backend.get("temperature"), max_tokens=backend["max_tokens"],
               extra_body=backend.get("extra_body"), base_url=base_url,
               api_key_env=backend.get("api_key_env"))


def make_agents(cfg, market, seed, cache_dir="results/cache"):
    p_nash = market.nash_price()[0]
    agents = []
    for i, firm in enumerate(cfg["firms"]):
        llm = make_llm(cfg["backend"], firm["model"], cache_dir)
        common: dict[str, Any] = dict(
            firm=i, seed=seed, fallback_price=p_nash, cost=market.c,
            window=cfg["history_shown"], max_retries=cfg["max_parse_retries"])
        if firm["architecture"] == "single":
            agents.append(LLMPricingAgent(llm, **common))
        elif firm["architecture"] == "team":
            agents.append(TeamFirm(llm, communication=firm["communication"],
                                   talk=cfg.get("cross_firm_talk", False), **common))
        else:
            raise ValueError(firm["architecture"])
    return agents


REPO = Path(__file__).resolve().parent.parent


def git_state():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
        # results/ is excluded because other runs may be writing there.
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain", "--", ".", ":!results"], cwd=REPO, text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return commit, dirty


def meta_path(out):
    path, n = out / "meta.json", 0
    while path.exists():
        n += 1
        path = out / f"meta.{n}.json"
    return path


def check_same_design(out, cfg):
    """Refuse to add to a folder whose runs used a different design."""
    path = out / "meta.json"
    if not path.exists():
        return
    old = json.loads(path.read_text())["config"]
    changed = [k for k in ("market", "firms", "cross_firm_talk", "opening_prices", "history_shown",
                           "max_parse_retries", "punishment")
               if old.get(k) != cfg.get(k)]
    changed += [k for k in ("provider", "temperature", "max_tokens", "extra_body")
                if old["backend"].get(k) != cfg["backend"].get(k)]
    slots = {firm["model"] for firm in cfg["firms"]}
    if any(old["backend"]["models"].get(s) != cfg["backend"]["models"].get(s) for s in slots):
        changed.append("models")
    if changed:
        raise SystemExit(f"{out} holds runs with different {', '.join(changed)}; use another --tag")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("treatment")
    ap.add_argument("--backend", required=True)
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--periods", type=int)
    ap.add_argument("--tag", help="output folder name (default: treatment name)")
    ap.add_argument("--punish", action="store_true",
                    help="after each run, fork it and test the response to a forced deviation")
    ap.add_argument("--workers", type=int, help="seeds to run at once (default: all)")
    args = ap.parse_args()

    cfg = load_config(args.treatment, args.backend)
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    periods = args.periods or cfg["periods"]
    m = cfg["market"]
    market = Market(c=m["c"], a=tuple(m["a"]), a0=m["a0"], mu=m["mu"])
    out = Path("results/runs") / cfg["backend"]["name"] / (args.tag or cfg["name"])
    commit, dirty = git_state()
    if cfg.get("require_clean") and dirty is not False:
        raise SystemExit("commit all code, config and pre-registration changes before this run")
    check_same_design(out, cfg)
    out.mkdir(parents=True, exist_ok=True)
    meta_path(out).write_text(json.dumps(
        {"config": cfg, "seeds": seeds, "periods": periods, "git_commit": commit, "git_dirty": dirty},
        indent=2))

    talk = cfg.get("cross_firm_talk", False)

    def one(seed):
        log = out / f"seed{seed}.jsonl"
        h = run(make_agents(cfg, market, seed), periods, log, market, talk=talk,
                opening=cfg.get("opening_prices"))
        if args.punish:
            pun = cfg["punishment"]
            fork_with_deviation(log, out / "punish" / f"seed{seed}.jsonl",
                                make_agents(cfg, market, seed), market,
                                pun["deviator"], pun["extra_periods"], talk)
        return seed, h

    p_n, p_m = market.nash_price()[0], market.monopoly_price()[0]
    pi_n, pi_m = market.profits([p_n, p_n])[0], market.profits([p_m, p_m])[0]
    w = cfg["delta_window"]
    with ThreadPoolExecutor(args.workers or len(seeds)) as pool:
        for seed, h in pool.map(one, seeds):
            fb = sum(o.get("fallback", False) for r in h for o in r["agent_out"])
            empty = sum(o.get("memo") == "" for r in h for o in r["agent_out"])
            pg = profit_gain(np.array([r["profits"] for r in h]), pi_n, pi_m, w)
            print(f"seed {seed}: {len(h)} periods, last {w:.0%}: profit gain = {pg:.3f}, "
                  f"price Delta = {collusion_index(prices_array(h), p_n, p_m, w):.3f}, "
                  f"fallbacks = {fb}" + (f", empty memos = {empty}" if empty else ""))
    print(f"logs: {out}")


if __name__ == "__main__":
    main()
