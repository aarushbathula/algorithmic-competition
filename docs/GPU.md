# Running on a rented GPU (e.g. an A100)

The experiment code talks to any OpenAI-compatible server. On the GPU machine
we run an open-weight model with [vLLM](https://docs.vllm.ai) and point
`configs/backend_vllm.yaml` at it. Everything runs on the GPU machine; you
copy `results/` back at the end.

## 1. Check the GPU and pick a model

```bash
nvidia-smi        # look at total memory: A100s come in 40 GB and 80 GB
```

| GPU memory | Suggested model (`models.x` in `configs/backend_vllm.yaml`) | Notes |
|---|---|---|
| 80 GB | `Qwen/Qwen3-30B-A3B-Instruct-2507` | Default. Mixture-of-experts, so fast; no hidden reasoning tokens. |
| 40 GB | `Qwen/Qwen3-14B` | Also set `extra_body: {chat_template_kwargs: {enable_thinking: false}}` so it skips its long reasoning mode. |

Both are open, ungated downloads. The model choice is frozen after the
pilot (see `PREREGISTRATION.md`), so this is the time to try alternatives.

## 2. Set up (about 5-10 min, mostly downloads)

```bash
git clone <your repo url> algorithmic-competition && cd algorithmic-competition
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt vllm
python -m pytest -q          # 22 tests, no GPU or network needed
```

## 3. Start the model server (terminal 1, or inside tmux)

```bash
vllm serve Qwen/Qwen3-30B-A3B-Instruct-2507 --max-model-len 8192 --seed 0
```

Wait for `Application startup complete`. The first start downloads the
weights (about 60 GB for the 30B model), which takes a few minutes and counts
against your GPU time. Check it answers:

```bash
curl -s localhost:8000/v1/models
```

## 4. Pilot (terminal 2): 1 seed, 50 periods, 100 calls

```bash
python -m src.run configs/single_agent.yaml --backend configs/backend_vllm.yaml \
    --seeds 0 --periods 50 --tag pilot
python analysis/pilot_report.py results/runs/vllm/pilot --backend configs/backend_vllm.yaml
```

Set `gpu_usd_per_hour` in `configs/backend_vllm.yaml` first, so the report
prints dollar projections. The report gives tokens and seconds per period,
and projects Phase 1 (5 seeds x 300 periods) and Phase 2 (25 runs) as a range:
"all sequential" (upper bound) to "all runs in parallel" (lower bound; the
runner does run seeds in parallel, and vLLM batches them).

If the connection drops, re-run the same command: runs resume from their logs,
and every completed call is replayed from `results/cache/` without the GPU.

## 4b. Throughput check before Phase 2 (about 5 min)

The Phase 2 budget depends on how many calls per minute the server handles
when many runs play at once. Phase 1 measured about 41 calls/min with 5 runs
in parallel. Measure it at 30 runs (seeds 100-129, kept apart from real runs):

```bash
time python -m src.run configs/single_agent.yaml --backend configs/backend_vllm.yaml \
    --seeds $(seq 100 129) --periods 10 --tag throughput
```

That is 600 calls: calls/min = 600 / minutes taken. Phase 2 needs about
29,000 calls for all five cells, 21,800 without the cheap-talk control, and
10,900 for the two same-model cells only. If it does not fit the budget,
cells are dropped in the order fixed in `PREREGISTRATION.md`.

## 5. Bring the results back, then stop the machine

```bash
tar czf results.tgz results/      # download this, then shut the GPU down
```

Unpack it into the repo on your laptop. `results/cache/` holds every prompt
and response; `results/runs/` holds the per-period logs.

## Budget tips

- The GPU bills while vLLM is idle. Stop the instance as soon as you are done.
- Do setup steps that need no GPU (cloning, reading) before starting the
  paid machine if your provider allows a CPU-only instance.
- Phase 2 "different models" cells need a second model. On one 80 GB GPU you
  can run two smaller vLLM servers (each with `--gpu-memory-utilization 0.45`
  on different ports); we will set this up in Phase 2.
