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
python -m pytest -q          # 43 tests, no GPU or network needed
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

## 4b. Phase 2: throughput and smoke check first (about 5-10 min)

The Phase 2 budget depends on how many calls per minute the server handles
when many runs play at once (Phase 1: about 41 calls/min with 5 runs). This
also checks that the team prompts parse. Seeds 100-129 are throwaway runs:

```bash
time python -m src.run configs/team_full_same.yaml --backend configs/backend_vllm.yaml \
    --seeds $(seq 100 129) --periods 10 --tag throughput
```

That is 1,200 calls (30 runs x 10 periods x analyst + manager for 2 firms):
calls/min = 1200 / minutes taken. Every line should say `fallbacks = 0` and
no `empty memos`. Phase 2 needs about 29,000 calls for all five cells,
21,800 without the cheap-talk control, and 10,900 for the two same-model cells
only (hours = calls / calls-per-min / 60). Decide which cells fit **before**
starting Phase 2, dropping cells in the order fixed in `PREREGISTRATION.md`,
and note the decision (send it to me and I will add the amendment).

## 4c. Phase 2 runs

Run the chosen cells at the same time, so vLLM can batch all of them, inside
tmux or with nohup so a dropped connection does not stop them:

```bash
for c in team_none_same team_full_same; do
  nohup python -m src.run configs/$c.yaml --backend configs/backend_vllm.yaml --punish \
      > results/$c.log 2>&1 &
done
wait; tail -n 16 results/team_*.log
```

Add `team_none_diff team_full_diff` and `control_cheaptalk` to the list if
they fit. Each cell is 15 seeds x 100 periods, then a punishment fork per seed
(`results/runs/vllm/<cell>/punish/`). If anything stops, run the same
command again: it resumes. If you extend a run that already has a punishment
fork, the runner raises a `stale fork` error; delete or move that fork and rerun.

**Different-model cells need a second model running at the same time.** The
default model X (Qwen3-30B-A3B, about 61 GB in bf16) leaves too little room on
one 80 GB A100 for a second server, so these cells need either a second GPU or
a quantized X (which would no longer be the Phase 1 model). Set the model in
`models.y` and its server in `base_urls: {y: http://localhost:8001/v1}` in
`configs/backend_vllm.yaml`.

## 4d. Opening-price experiment

Merge or commit the pre-registration first: these configs refuse to run with
uncommitted changes outside `results/`. Use the Phase 2 model revision:

```bash
pip install vllm==0.11.2
vllm serve Qwen/Qwen3-30B-A3B-Instruct-2507 --revision 0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe \
    --max-model-len 8192 --seed 0
```

Smoke run: 1,620 calls. Every line should say `fallbacks = 0` and no `empty memos`.

```bash
mkdir -p results/logs
time (for c in low_none low_full high_none high_full; do
  python -m src.run configs/open_$c.yaml --backend configs/backend_vllm.yaml \
      --seeds $(seq 900 914) --periods 10 --tag smoke_open_$c > results/logs/smoke_$c.log 2>&1 &
done; wait); tail -n 16 results/logs/smoke_*.log
```

The main runs are 70,800 calls: hours = 70,800 / (1,620 / minutes taken) / 60.
If that is too expensive, change the sample **now**, in the configs, in `SEEDS`
in `analysis/opening_experiment.py` and in `PREREGISTRATION.md`, and commit.

```bash
for c in low_none low_full high_none high_full; do
  nohup python -m src.run configs/open_$c.yaml --backend configs/backend_vllm.yaml \
      --workers 15 > results/logs/open_$c.log 2>&1 &
done; wait
python analysis/opening_experiment.py
```

`--workers 15` keeps 60 runs in play at once, so requests do not queue past the
client's timeout. If anything stops, run the same command again: it resumes.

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
