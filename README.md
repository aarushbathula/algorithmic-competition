# Cooperation inside the firm, collusion between firms?

Do LLM pricing agents charge higher prices when each firm is a *team* of agents
that communicate internally, even though the two firms never talk to each
other? Repeated logit Bertrand duopoly (Calvano et al. 2020) with the
information structure of Fish, Gonczarowski & Shorrer (2024).

Status: Phase 2 same-model cells are done (Qwen3-30B-A3B, 15 runs each). The
registered test on profit gain is **inconclusive** (+0.20, 95% CI about -0.38 to
+0.77). Prices were higher with memos, but the gap was already there in period 1.
Next: the opening-price experiment, pre-registered and not yet run (last
amendment in [PREREGISTRATION.md](PREREGISTRATION.md), commands in
[docs/GPU.md](docs/GPU.md) section 4d).
Not run in Phase 2: `team_none_diff`, `team_full_diff` and `control_cheaptalk`
(see the [recorded scope](results/runs/vllm/phase2_scope.yaml)).

## Setup

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv -r requirements.txt
```

## Tests and baselines

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m src.baselines     # ~3 min; writes results/baselines/
```

## Running with an LLM

Pilot on a GPU with an open-weight model: see [docs/GPU.md](docs/GPU.md).
With the Anthropic API instead (needs `ANTHROPIC_API_KEY`):

```bash
.venv/bin/python -m src.run configs/single_agent.yaml --backend configs/backend_anthropic.yaml --seeds 0 --periods 50 --tag pilot
.venv/bin/python analysis/pilot_report.py results/runs/anthropic/pilot --backend configs/backend_anthropic.yaml
```

## Layout

- `src/env.py`: demand, profits, Nash/monopoly prices, collusion index
- `src/runner.py`: resumable repeated-game loop, one JSONL line per period
- `src/agents.py`: agent interface, LLM pricing agent and its prompt
- `src/llm.py`: provider (Anthropic or OpenAI-compatible, Qwe/DeepSeek) with on-disk call cache
- `src/run.py`: run a treatment config; `analysis/pilot_report.py`: cost projection
- `src/qlearning.py`, `src/baselines.py`: non-LLM sanity baselines
- `configs/`: one YAML per treatment, plus `base.yaml`
- `results/`: raw logs; `analysis/`: figures and stats; `paper/`: the note
