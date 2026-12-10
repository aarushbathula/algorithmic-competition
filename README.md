# Cooperation inside the firm, collusion between firms?

Do LLM pricing agents charge higher prices when each firm is a *team* of agents
that communicate internally, even though the two firms never talk to each
other? Repeated logit Bertrand duopoly (Calvano et al. 2020) with the
information structure of Fish, Gonczarowski & Shorrer (2024).

Status: Phase 0 (scaffold, pre-registration, non-LLM baselines). See
[PREREGISTRATION.md](PREREGISTRATION.md).

## Setup

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv -r requirements.txt
```

## Tests and baselines

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m src.baselines     # ~3 min; writes results/baselines/
```

## Layout

- `src/env.py`: demand, profits, Nash/monopoly prices, collusion index
- `src/runner.py`: resumable repeated-game loop, one JSONL line per period
- `src/agents.py`: agent interface (LLM agents from Phase 1)
- `src/qlearning.py`, `src/baselines.py`: non-LLM sanity baselines
- `configs/`: one YAML per treatment, plus `base.yaml`
- `results/`: raw logs; `analysis/`: figures and stats; `paper/`: the note
