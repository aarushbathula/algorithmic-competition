# Run the experiment on a GPU

The code calls any OpenAI-compatible server. These steps use
[vLLM](https://docs.vllm.ai) with the model and versions of the reported runs.
The model needs an 80 GB GPU such as an A100, and its weights are a download of
about 60 GB.

## Install

```bash
git clone https://github.com/aarushbathula/algorithmic-competition.git
cd algorithmic-competition
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt vllm==0.11.2
python -m pytest -q
```

## Start the model server

```bash
vllm serve Qwen/Qwen3-30B-A3B-Instruct-2507 \
    --revision 0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe \
    --max-model-len 8192 --seed 0
```

Wait for `Application startup complete`, then run the other commands in a second
terminal. vLLM applies the model's default `top_p` of 0.8 and `top_k` of 20. To
use another model or port, edit `configs/backend_vllm.yaml`.

## Run a pilot

```bash
python -m src.run configs/single_agent.yaml --backend configs/backend_vllm.yaml \
    --seeds 0 --periods 50 --tag pilot
python analysis/pilot_report.py results/runs/vllm/pilot --backend configs/backend_vllm.yaml
```

The report projects tokens and time for the full design. It also projects cost
if you set `gpu_usd_per_hour` in the backend file.

## Run the memo experiment

The reported runs are already in `results/runs/vllm/`, and the runner skips
finished runs. Pass `--tag` to write new ones to another folder.

```bash
for c in team_none_same team_full_same; do
  python -m src.run configs/$c.yaml --backend configs/backend_vllm.yaml --punish --tag new_$c &
done; wait
```

Each condition is 15 runs of 100 periods. `--punish` then continues each run
with one forced price cut and 20 free periods. The two conditions make about
10,900 calls. The throughput check measured 154 calls per minute on one A100.

If a run stops, repeat the command to resume it. If you extend a run that
already has a forced price cut, the runner stops with a `stale fork` error.
Move or delete that fork and repeat the command.

The conditions with two models need a second server. Set its model in `models.y`
and its address in `base_urls`.

## Run the opening-price experiment

These configs refuse to start if there are uncommitted changes outside
`results/`. The four conditions make 70,800 calls.

```bash
for c in low_none low_full high_none high_full; do
  python -m src.run configs/open_$c.yaml --backend configs/backend_vllm.yaml --workers 15 &
done; wait
python analysis/opening_experiment.py
```

`--workers 15` limits the server to 60 runs at once, so that requests do not
reach the client's timeout.
