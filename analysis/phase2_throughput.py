"""Pre-registered throughput check of the model server.

    python analysis/phase2_throughput.py
"""
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter


def main():
    seeds = list(range(100, 130))
    directory = Path('results/runs/vllm/throughput')
    if directory.exists():
        raise SystemExit(f'{directory} already exists; a resumed run cannot measure uncached throughput.')
    command = [sys.executable, '-u', '-m', 'src.run', 'configs/team_full_same.yaml',
               '--backend', 'configs/backend_vllm.yaml', '--seeds', *map(str, seeds),
               '--periods', '10', '--tag', directory.name]
    started = perf_counter()
    subprocess.run(command, check=True)
    elapsed_seconds = perf_counter() - started
    outcomes = []
    for seed in seeds:
        with (directory / f'seed{seed}.jsonl').open() as stream:
            history = [json.loads(line) for line in stream]
        assert [row['period'] for row in history] == list(range(10)), seed
        outcomes.extend(agent for row in history for agent in row['agent_out'])
    stats = dict(elapsed_seconds=elapsed_seconds, planned_calls=len(outcomes) * 2,
                 recorded_calls=sum(len(o['calls']) + len(o['analyst_calls']) for o in outcomes),
                 fallbacks=sum(o['fallback'] for o in outcomes),
                 empty_memos=sum(not o['memo'].strip() for o in outcomes))
    (directory / 'throughput_summary.json').write_text(json.dumps(stats, indent=2) + '\n')
    print(json.dumps(stats), flush=True)
    if stats['fallbacks'] or stats['empty_memos']:
        raise SystemExit('Throughput check failed the preregistered parsing gate.')


if __name__ == '__main__':
    main()
