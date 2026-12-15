#!/usr/bin/env python3
"""Plan and run the orthogonal arm's experiments as a queue inside one Slurm job.

    python -m ortho.grid --tier smoke                 # show the plan and what is done
    python -m ortho.grid --tier smoke --run           # run it here (inside a Skipjack job)
    sbatch ortho/skipjack/ortho_queue.sbatch --tier lr   # the same, as a job

Skipjack's class QOS allows one job per user (queued or running), capped at 4 h. So a job
works through a whole tier: runs whose results.json exists are skipped, no run is started
without enough time left for it, and a run that is cut off resumes from its last finished
task. Resubmit the same command until it reports that every run is done.

Tiers (tiny scale: 6 items per task, 5 tasks, Qwen3-1.7B-Base, rank 8, all 7 projections):

  smoke        orth_r8, 2 tasks, merge + si_sd_replay_merge, Symbol-QA, seed 41.
               Checks GPU, memory, the teacher-adapter path, merging and orth_stats.jsonl.
  lr           orth_r8 on the dev tasks 50-54, every learning rate in --lrs, both methods,
               3 datasets, seed 41. Choose with: python -m ortho.report lr
  lr_controls  the same for the merged additive controls add_r4 and add_r8 at 5e-4 / 1e-3.
               Skip add_r8 (--arms add_r4) if the base owner's merged sweep is copied in.
  main         orth_r8 on the report tasks 0-4, both methods, 3 datasets, seeds 41 and 42,
               at the chosen rates (--lr-merge, --lr-anchored).
  controls     add_r4 and add_r8 merged, same items, seeds and micro-batch as main, at their
               own chosen rates. Compare with: python -m ortho.report compare

Anchored runs (si_sd_replay_merge) use micro-batch 4 (2 x 4 with gradient accumulation; the
team measured an out-of-memory at batch 8 on a 20 GB slice); plain merge runs keep batch 8.
An operator is only ever compared with a control that used the same setting.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ortho.run import BATCH, is_done, namespace, run, run_key  # noqa: E402

DATASETS = ['symbol_qa', 'llm_qa', 'real_qa']
METHODS = ['merge', 'si_sd_replay_merge']  # cheap plain runs first, then anchored
ARMS = {'orth_r8': ('orthogonal', 8), 'add_r8': ('additive', 8), 'add_r4': ('additive', 4)}
# Learning-rate grid for the orthogonal operator. Higher than the spec's 5e-4 / 1e-3 because,
# under AdamW, its update W (Q - I) is far smaller per step than additive LoRA's rho B A at the
# same rate: measured on a 1024 x 1024 layer with PEFT's init, 10 steps, |dW|/|W| is 12-15x
# smaller at 5e-4 and 1e-3 (0.2-0.5% of W) and comparable to additive at 5e-4 - 1e-3 only at
# ~1e-2 (ortho/README.md). 1e-3 keeps one rate in common with the team's grid; 5e-4 is dropped.
ORTHO_LRS = [1e-3, 3e-3, 1e-2]
CONTROL_LRS = [5e-4, 1e-3]
TIERS = {
    # top of the grid: a visible rotation in orth_stats.jsonl, and the least stable rate
    'smoke': dict(arms=['orth_r8'], seeds=[41], datasets=['symbol_qa'], n_tasks=2, lrs=[1e-2]),
    'lr': dict(arms=['orth_r8'], seeds=[41], task_offset=50, lrs=ORTHO_LRS),
    'lr_controls': dict(arms=['add_r4', 'add_r8'], seeds=[41], task_offset=50, lrs=CONTROL_LRS),
    'main': dict(arms=['orth_r8'], seeds=[41, 42], chosen_lr=True),
    'controls': dict(arms=['add_r4', 'add_r8'], seeds=[41, 42], chosen_lr=True),
}
# Minutes to reserve before starting a run on a 2g.20gb slice (from the team's Skipjack
# timings at tiny scale: a 5-task merge run ~1.5 min of training, an anchored task ~5.5 min
# after the first, plus model loads and evaluation). A run is never started with less.
NEED_MINUTES = {'merge': 12, 'si_sd_replay_merge': 45}


def plan(tier, datasets=None, seeds=None, arms=None, lrs=None, lr_merge=None,
         lr_anchored=None, anchored_micro_batch=4, methods=None, output_root=None,
         drop_weights=True, model=None, upstream=None):
    """The runs of a tier, as argument namespaces for ortho.run.run."""
    spec = TIERS[tier]
    chosen = [arm for arm in spec['arms'] if not arms or arm in arms]
    if not chosen:
        raise ValueError(f'none of {arms} is an arm of tier {tier!r} ({spec["arms"]})')
    if spec.get('chosen_lr') and (lr_merge is None or lr_anchored is None):
        raise ValueError(f'tier {tier!r} runs at the chosen rates: pass --lr-merge and '
                         '--lr-anchored (from python -m ortho.report lr)')
    jobs = []
    for method in methods or METHODS:
        if spec.get('chosen_lr'):
            rates = [lr_merge if method == 'merge' else lr_anchored]
        else:
            rates = lrs or spec.get('lrs') or [5e-4]
        micro = anchored_micro_batch if 'replay' in method else BATCH
        for dataset in datasets or spec.get('datasets') or DATASETS:
            for arm in chosen:
                operator, rank = ARMS[arm]
                for lr in rates:
                    for seed in seeds or spec['seeds']:
                        a = namespace(dataset=dataset, method=method, operator=operator,
                                      rank=rank, n_tasks=spec.get('n_tasks', 5),
                                      items_per_task=6, task_offset=spec.get('task_offset', 0),
                                      lr=lr, seed=seed, micro_batch=micro,
                                      prune_checkpoints=True, drop_weights=drop_weights)
                        if output_root is not None:
                            a.output_root = Path(output_root)
                        if model is not None:
                            a.model = model
                        if upstream is not None:
                            a.upstream = Path(upstream)
                        a.arm = arm
                        jobs.append(a)
    return jobs


def name(a):
    short = {'symbol_qa': 'sym', 'llm_qa': 'llm', 'real_qa': 'real'}[a.dataset]
    return f'{short}-{a.arm}-{a.method}-lr{a.lr:g}-s{a.seed}'


def parse_time_left(text):
    """Slurm's TimeLeft ([D-]HH:MM:SS, MM:SS) in minutes; None if unknown or unlimited."""
    text = (text or '').strip()
    if not text or text in ('INVALID', 'UNLIMITED', 'NOT_SET'):
        return None
    days = 0
    if '-' in text:
        d, text = text.split('-', 1)
        days = int(d)
    parts = [int(x) for x in text.split(':')]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, s = parts
    return days * 1440 + h * 60 + m + s / 60


class Clock:
    """Minutes left in this Slurm job (squeue), else from --job-minutes and the start time."""

    def __init__(self, job_minutes):
        import os
        self.job = os.environ.get('SLURM_JOB_ID')
        self.start = time.monotonic()
        self.job_minutes = job_minutes

    def minutes_left(self):
        if self.job and shutil.which('squeue'):
            try:
                text = subprocess.run(['squeue', '-h', '-j', self.job, '-o', '%L'],
                                      capture_output=True, text=True, timeout=30).stdout
                left = parse_time_left(text)
                if left is not None:
                    return left
            except (OSError, subprocess.SubprocessError, ValueError):
                pass
        if self.job_minutes is None:
            return float('inf')
        return self.job_minutes - (time.monotonic() - self.start) / 60


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--tier', choices=TIERS, required=True)
    p.add_argument('--run', action='store_true', help='run the queue (default: show the plan)')
    p.add_argument('--datasets', nargs='+', choices=DATASETS, default=None)
    p.add_argument('--methods', nargs='+', choices=METHODS, default=None)
    p.add_argument('--seeds', type=int, nargs='+', default=None)
    p.add_argument('--arms', nargs='+', choices=list(ARMS), default=None)
    p.add_argument('--lrs', type=float, nargs='+', default=None,
                   help='override the learning-rate grid of the lr tiers')
    p.add_argument('--lr-merge', type=float, default=None, help='chosen rate for merge runs')
    p.add_argument('--lr-anchored', type=float, default=None,
                   help='chosen rate for si_sd_replay_merge runs')
    p.add_argument('--anchored-micro-batch', type=int, default=4)
    p.add_argument('--output-root', type=Path, default=None)
    p.add_argument('--model', default=None,
                   help='base model (default Qwen/Qwen3-1.7B-Base, the project backbone)')
    p.add_argument('--upstream', type=Path, default=None,
                   help='ComposeCL clone (default third_party/compose-cl)')
    p.add_argument('--keep-weights', action='store_true',
                   help='keep the final merged checkpoint of every run (~3.4 GB each)')
    p.add_argument('--job-minutes', type=float, default=240,
                   help='job length when squeue cannot tell (Skipjack cap: 240)')
    a = p.parse_args()

    jobs = plan(a.tier, a.datasets, a.seeds, a.arms, a.lrs, a.lr_merge, a.lr_anchored,
                a.anchored_micro_batch, a.methods, a.output_root, not a.keep_weights,
                a.model, a.upstream)
    todo = [j for j in jobs if not is_done(j)]
    print(f'tier {a.tier}: {len(jobs)} run(s), {len(jobs) - len(todo)} done, {len(todo)} to go')
    for job in jobs:
        print(f"  {'done' if is_done(job) else 'todo'}  {name(job):55s} {run_key(job)}")
    if not a.run:
        print('(plan only; add --run inside a GPU job, or submit ortho/skipjack/ortho_queue.sbatch)')
        return

    clock = Clock(a.job_minutes)
    ran, failed, deferred = [], [], []
    for job in todo:
        need = NEED_MINUTES[job.method]
        left = clock.minutes_left()
        if left < need:
            print(f'== {left:.0f} min left (< {need}): not starting {name(job)}', flush=True)
            deferred.append(job)
            continue
        print(f'\n== run {name(job)} ({left:.0f} min left) ==', flush=True)
        try:
            run(job)
            ran.append(job)
        except Exception:  # one failed run must not stop the rest of the queue
            traceback.print_exc()
            print(f'== FAILED: {name(job)}', flush=True)
            failed.append(job)

    print(f'\n== tier {a.tier}: {len(ran)} ran, {len(failed)} failed, '
          f'{len(jobs) - len(todo)} already done, {len(deferred)} left for the next job')
    for job in failed:
        print(f'   failed: {name(job)}  ({run_key(job)})')
    if failed or deferred:
        print('== resubmit the same command to continue (a resubmit retries failed runs)')
    else:
        print('== every run in this tier is done')


if __name__ == '__main__':
    main()
