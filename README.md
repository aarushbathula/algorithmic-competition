# Cooperation inside the firm, collusion between firms?

Do LLM pricing agents charge higher prices when each firm is a *team* of agents
that communicate internally, even though the two firms never talk to each
other? Repeated logit Bertrand duopoly (Calvano et al. 2020) with the
information structure of Fish, Gonczarowski & Shorrer (2024).

Status: The scoped Phase 2 run is complete. Both same-model treatments finished
15 seeds of 100 periods each, with a punishment fork per seed and no main runs
excluded. The primary profit-gain comparison was inconclusive. The two
different-model treatments and cheap-talk control were not run; see the
[recorded Phase 2 scope](results/runs/vllm/phase2_scope.yaml), the
[Phase 2 analysis](analysis/phase2_qwen_a100.ipynb), and
[PREREGISTRATION.md](PREREGISTRATION.md) for the scope deviation and results.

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
- `src/llm.py`: provider (Anthropic or OpenAI-compatible) with on-disk call cache
- `src/run.py`: run a treatment config; `analysis/pilot_report.py`: cost projection
- `src/qlearning.py`, `src/baselines.py`: non-LLM sanity baselines
- `configs/`: one YAML per treatment, plus `base.yaml`
- `results/`: raw logs; `analysis/`: figures and stats; `paper/`: the note
