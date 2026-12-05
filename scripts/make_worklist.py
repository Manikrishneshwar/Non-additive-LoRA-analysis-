#!/usr/bin/env python3
"""Turn the queued single-run jobs into a work list for slurm/worker.sbatch.

    python scripts/make_worklist.py --out worklist/items.txt

Reads this user's PENDING jobs that were submitted with slurm/run_operator.sbatch (by
scripts/make_grid.py), recovers each one's settings from its submit line, and writes one
line per run:  index|queued job id|job name|KEY=VALUE,KEY=VALUE,...

With --plan FILE (or '-' for stdin) it reads the sbatch lines that make_grid.py prints
instead of asking Slurm, and writes '-' as the queued job id (nothing to cancel). Use that
on a cluster that has no single-job queue, e.g. for the Skipjack lane.

Order is what a worker runs first: the core sweep (cheap vanilla runs, then anchored runs,
seed by seed) before the dev-task learning-rate sweep, before the merged-LoRA runs. The
queued job id lets a worker cancel that single job when it takes the run over.
"""
from __future__ import annotations

import argparse
import getpass
import re
import subprocess
import sys
from pathlib import Path

SCRIPTS = ('run_operator.sbatch', 'run_skipjack.sbatch')


def parse_submit_line(line):
    """'sbatch -J NAME ... --export=ALL,K=V,... slurm/run_operator.sbatch' -> (name, [(K, V)]).

    Returns None for any job that is not a run submitted with run_operator.sbatch."""
    if not any(script in line for script in SCRIPTS):
        return None
    name = re.search(r'-J\s+(\S+)', line)
    export = re.search(r'--export=ALL,(\S+)', line)
    if not name or not export:
        return None
    pairs = [tuple(item.split('=', 1)) for item in export.group(1).split(',') if '=' in item]
    return name.group(1), pairs


def order_key(item):
    """Core sweep first (vanilla before anchored), then the dev LR sweep, then merged runs."""
    name, pairs = item
    env = dict(pairs)
    merged = 'merge' in env.get('METHOD', '')
    sweep = bool(env.get('TASK_OFFSET'))
    group = 2 if merged else 1 if sweep else 0
    return (group, 0 if env.get('METHOD') == 'vanilla' else 1,
            env.get('SEED', ''), env.get('DATASET', ''), name)


def build(jobs):
    """jobs: [(job_id, submit_line)] -> work-list lines, ordered, indexed from 1."""
    parsed = []
    for job_id, line in jobs:
        got = parse_submit_line(line)
        if got:
            parsed.append((job_id, got))
    parsed.sort(key=lambda j: order_key(j[1]))
    return [f'{i:03d}|{job_id}|{name}|' + ','.join(f'{k}={v}' for k, v in pairs)
            for i, (job_id, (name, pairs)) in enumerate(parsed, 1)]


def pending_jobs(user):
    ids = subprocess.run(['squeue', '-u', user, '-t', 'PD', '-h', '-o', '%i'],
                         capture_output=True, text=True, check=True).stdout.split()
    if not ids:
        return []
    out = subprocess.run(['sacct', '-j', ','.join(ids), '-X', '-n', '-P', '-o',
                          'JobID,SubmitLine%1000'],
                         capture_output=True, text=True, check=True).stdout
    return [tuple(row.split('|', 1)) for row in out.splitlines() if '|' in row]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, default=Path('worklist/items.txt'))
    p.add_argument('--user', default=getpass.getuser())
    p.add_argument('--plan', help="read make_grid.py's printed sbatch lines from FILE ('-': stdin)")
    a = p.parse_args()
    if a.plan:
        text = sys.stdin.read() if a.plan == '-' else Path(a.plan).read_text()
        jobs = [('-', row.strip()) for row in text.splitlines() if row.startswith('sbatch ')]
    else:
        jobs = pending_jobs(a.user)
    lines = build(jobs)
    if not lines:
        raise SystemExit('no run_operator.sbatch / run_skipjack.sbatch jobs found')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text('\n'.join(lines) + '\n')
    print(f'{len(lines)} runs -> {a.out}')


if __name__ == '__main__':
    main()
