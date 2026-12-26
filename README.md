# Do analyst memos make LLM pricing agents collude?

Two firms set prices against each other for 100 periods. An LLM manager sets
each firm's price. In half of the runs, a second LLM within the same firm studies
the market and writes the manager a memo every period. The two firms never
communicate. The question is whether communication inside each firm raises
prices between the firms.

The market is the repeated logit Bertrand duopoly of Calvano et al. (2020).
The agents see what they see in Fish, Gonczarowski and Shorrer (2024): their
own prices, sales and profits, and the rival's past prices.

## Results

![Prices by period in each run, with and without an analyst memo](results/phase2_prices.png)

*Mean price of the two firms. Thin lines are runs, thick lines are means over
15 runs.*

The pre-registered test is **inconclusive**. Memos changed the profit gain
(0 at the Nash equilibrium, 1 at joint monopoly) by +0.20, with a 95% interval
of -0.39 to +0.77. Profit gain replaced a price index as the primary outcome after
a pilot with one agent per firm and before these runs. The price index is now
secondary. It rose by 1.26 (+0.69 to +1.78).

| | No memo | Memo | Difference (95% CI) |
|---|---|---|---|
| Profit gain, periods 81-100 (primary) | -0.09 | 0.12 | +0.20 (-0.39 to +0.77) |
| Mean price, periods 81-100 | 1.53 | 2.10 | +0.57 (+0.31 to +0.81) |
| Mean price, period 1 | 1.45 | 2.24 | +0.79 (+0.55 to +1.01) |
| Runs ending above the monopoly price | 1 of 15 | 12 of 15 | |

The late price is a registered secondary outcome. The period 1 and monopoly
comparisons were chosen after seeing the data. They show three things:

- Prices were higher with memos, but profits were not clearly higher. Most memo
  runs ended above the monopoly price of 1.92, where the two firms
  together would earn more at the monopoly price.
- The gap was there in period 1, before either firm had seen its rival. It
  cannot have started as a response to the rival.
- There is little sign of punishment. Each run was continued with one firm forced
  to its short-run best price. That was a price cut in 22 of the 30 runs. The rival
  then lowered its own price in 2 of 8 runs without memos and 6 of 14 with memos.
  It later returned to its earlier level in none of the 8 and 3 of the 14.
  These prices should not be called collusion.

## Limits

- The runs use one model, Qwen3-30B-A3B-Instruct-2507, with 15 runs per
  condition. Only large effects on profit are detectable.
- The memo condition also makes an extra LLM call, so the design cannot separate
  communication from extra computation.
- Three registered conditions were not run: the two where the firms use
  different models, and the one where the firms can message each other. The registered
  coding of memo content was not done.
- The forced price raised one firm's price in 8 runs, 7 of them without memos.
  Those runs cannot test punishment.
- A follow-up that fixes the opening price is registered and implemented. Its
  main runs were not done because of compute cost.

Before the memo experiment, five baseline runs of 300 periods used one agent per
firm. Their profit gains ranged from -0.24 to 0.99, with a mean of 0.32.

[PREREGISTRATION.md](PREREGISTRATION.md) has the design, the decision rules and
every dated change, including departures from the registered plan.

## Reproduce

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv -r requirements.txt
.venv/bin/python analysis/phase2_results.py   # every number and the figure above
.venv/bin/python -m src.baselines             # fixed-price and Q-learning baselines, about 3 minutes
.venv/bin/python -m pytest -q
```

The per-period logs in `results/runs/` contain prices, profits, memos and the
managers' replies. The cache of raw API calls is not in the repository.
[docs/GPU.md](docs/GPU.md) explains how to run the experiment on a GPU.

## Layout

- `src/env.py`: demand, profits, Nash and monopoly prices
- `src/agents.py`: the agents and their prompts
- `src/runner.py`: the game loop, which can resume, and the forced price cut
- `src/run.py`: command line for running one condition
- `src/llm.py`: client for Anthropic and OpenAI-compatible servers, with a disk cache
- `src/qlearning.py`, `src/baselines.py`: baselines without an LLM
- `analysis/`: results, sample size and cost scripts
- `configs/`: one file per condition, the shared `base.yaml`, and the LLM backends

## Use of AI

I used Claude Code to help write and review the code, analysis and documentation.
The research question, design decisions and conclusions are mine, and I ran the LLM
experiments myself.

## References

- Calvano, Calzolari, Denicolò and Pastorello (2020). Artificial intelligence,
  algorithmic pricing, and collusion. *American Economic Review*, 110(10).
- Fish, Gonczarowski and Shorrer (2024). Algorithmic collusion by large language
  models. arXiv:2404.00806.
