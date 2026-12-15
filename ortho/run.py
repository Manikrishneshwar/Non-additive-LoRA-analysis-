#!/usr/bin/env python3
"""One ComposeCL run (train + evaluate) for the orthogonal arm or its additive controls.

    python -m ortho.run --dataset symbol_qa --method si_sd_replay_merge --operator orthogonal \
        --n-tasks 2 --items-per-task 6 --micro-batch 4

Builds the upstream commands with the shared scripts/run_experiment.py (same flags, same
data subsets, same run-directory names as the rest of the team) and changes only:

* the bridge: orthogonal training runs under ortho/bridge.py (ORTHO_BRIDGE=1), and the shared
  bridge is kept off (COMPOSE_LORA_OPERATOR=additive). Additive controls run plain upstream.
* --micro-batch N: each optimizer step is 8/N forward passes of N sequences with upstream's
  --grad_accum, i.e. the same 8 sequences and optimizer steps with less activation memory
  (needed for anchored runs on a 20 GB Skipjack slice). Non-default values add `_ub<N>` to
  the run directory, exactly as on the team's skipjack-microbatch-queue branch.
* resumability: a finished stage is never redone (training is skipped once its stage is
  recorded; evaluation once results.json exists). A run cut off mid-training resumes from its
  last finished task (upstream --resume, on by default).
* --drop-weights: after a successful evaluation, delete the model weight files of the run's
  checkpoints (a merged Qwen3-1.7B checkpoint is ~3.4 GB). Results, logs and orth_stats.jsonl
  stay.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.make_subset import build_subset  # noqa: E402
from scripts.run_experiment import (DATASET_PATHS, DEFAULT_LR, DEFAULT_UPSTREAM,  # noqa: E402
                                    TARGETS, commands, run_key as shared_run_key)

BATCH = 8  # the paper's sequences per optimizer step
MODEL = 'Qwen/Qwen3-1.7B-Base'  # the project's only backbone (PROJECT_SPEC section 8)
OPERATORS = ('orthogonal', 'additive')
WEIGHT_SUFFIXES = ('.safetensors', '.bin', '.pt', '.pth')


def parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--upstream', type=Path, default=DEFAULT_UPSTREAM)
    p.add_argument('--dataset', choices=DATASET_PATHS, default='symbol_qa')
    p.add_argument('--method', default='merge', choices=['merge', 'si_sd_replay_merge'],
                   help='orthogonal is merged-only: merge (no anchors) or si_sd_replay_merge')
    p.add_argument('--operator', choices=OPERATORS, default='orthogonal')
    p.add_argument('--rank', type=int, default=8)
    p.add_argument('--placement', choices=TARGETS, default='all')
    p.add_argument('--n-tasks', type=int, default=5)
    p.add_argument('--items-per-task', type=int, default=6)
    p.add_argument('--task-offset', type=int, default=0)
    p.add_argument('--subset-seed', type=int, default=0)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--lr', type=float, default=DEFAULT_LR)
    p.add_argument('--seed', type=int, default=41)
    p.add_argument('--model', default=MODEL)
    p.add_argument('--micro-batch', type=int, default=BATCH)
    p.add_argument('--output-root', type=Path, default=ROOT / 'runs')
    p.add_argument('--stage', choices=['train', 'evaluate', 'all'], default='all')
    p.add_argument('--prune-checkpoints', action='store_true',
                   help='upstream: keep only the final checkpoint after scoring')
    p.add_argument('--drop-weights', action='store_true',
                   help='delete checkpoint weight files after a successful evaluation')
    p.add_argument('--dry-run', action='store_true')
    return p


def namespace(**overrides):
    """Arguments for one run with this module's defaults (used by ortho/grid.py)."""
    a = parser().parse_args([])
    for key, value in overrides.items():
        setattr(a, key, value)
    return a


def shared_fields(a):
    """Fill the attributes scripts/run_experiment.py expects but this runner does not expose."""
    b = copy.copy(a)
    defaults = dict(alpha=None, poly_lambda=0.25, group_size=2, top_k=1, final_only=False,
                    moment_beta=0.95, moment_penalty=0.5, moment_floor=0.05,
                    moment_normalize=False)
    for key, value in defaults.items():
        if not hasattr(b, key):
            setattr(b, key, value)
    if b.items_per_task is not None and b.items_per_task <= 0:
        b.items_per_task = None
    return b


def run_key(a):
    """The shared run directory, plus `_ub<N>` before `_lr` like the team's micro-batch branch.

    Built from the shared run_key with the micro-batch and learning rate neutralised, so it
    is the same whether or not the micro-batch branch has been merged into scripts/.
    """
    b = shared_fields(a)
    b.lr, b.micro_batch = DEFAULT_LR, BATCH
    parts = shared_run_key(b).split('/')
    if a.micro_batch != BATCH:
        parts[3] += f'_ub{a.micro_batch}'
    if a.lr != DEFAULT_LR:
        parts[3] += f'_lr{a.lr:g}'
    return '/'.join(parts)


def validate(a):
    if a.micro_batch < 1 or BATCH % a.micro_batch:
        raise ValueError(f'micro-batch must divide {BATCH} (1, 2, 4 or 8)')
    if a.operator == 'orthogonal' and 'merge' not in a.method:
        raise ValueError('orthogonal is merged-only')


def set_flag(command, flag, value):
    i = command.index(flag)
    command[i + 1] = str(value)


def build(a):
    """(train command, evaluate command, run directory, manifest)."""
    validate(a)
    b = shared_fields(a)
    upstream = a.upstream.resolve()
    if not (upstream / 'experiments' / 'methods.py').is_file():
        raise SystemExit(f'ComposeCL not found at {upstream}: run bash scripts/bootstrap_upstream.sh')
    train, evaluate, _, meta = commands(b, upstream)
    out = a.output_root.resolve() / run_key(a)
    # The shared builder points upstream at its own run directory, which lacks the _ub<N>
    # suffix on main: point every output at this run's directory.
    set_flag(train, '--output_dir', out / 'checkpoints')
    set_flag(evaluate, '--checkpoint_dir', out / 'checkpoints')
    set_flag(evaluate, '--output_dir', out / 'results')
    set_flag(train, '--batch_size', a.micro_batch)
    set_flag(train, '--grad_accum', BATCH // a.micro_batch)
    if a.prune_checkpoints and '--prune_checkpoints' not in evaluate:
        evaluate.append('--prune_checkpoints')
    meta.update(micro_batch=a.micro_batch, grad_accum=BATCH // a.micro_batch,
                bridge='ortho' if a.operator == 'orthogonal' else 'none',
                prune_checkpoints=a.prune_checkpoints)
    return train, evaluate, out, meta


def environment(a, out, stage):
    env = os.environ.copy()
    upstream = a.upstream.resolve()
    env['PYTHONPATH'] = os.pathsep.join(
        [str(ROOT / 'ortho' / 'hooks'), str(ROOT), str(upstream), env.get('PYTHONPATH', '')])
    env['COMPOSE_LORA_OPERATOR'] = 'additive'  # the shared bridge never runs here
    env['ORTHO_BRIDGE'] = '1' if a.operator == 'orthogonal' and stage == 'train' else '0'
    env['ORTHO_STATS_DIR'] = str(out)  # orth_stats.jsonl: one line per merged task
    env['TOKENIZERS_PARALLELISM'] = 'false'
    env.setdefault('PYTHONIOENCODING', 'utf-8')  # upstream prints non-ASCII (e.g. alpha)
    return env


def stages_done(out):
    path = out / 'stages.jsonl'
    if not path.is_file():
        return set()
    done = set()
    for line in path.read_text().splitlines():
        try:
            done.add(json.loads(line)['stage'])
        except (ValueError, KeyError):
            continue
    return done


def results_path(out, seed):
    return out / 'results' / f'seed_{seed}' / 'results.json'


def is_done(a):
    return results_path(a.output_root.resolve() / run_key(a), a.seed).is_file()


def drop_weights(out):
    """Delete weight files under the run's checkpoints; returns bytes freed."""
    freed = 0
    root = out / 'checkpoints'
    if not root.is_dir():
        return 0
    for path in root.rglob('*'):
        if path.is_file() and path.suffix in WEIGHT_SUFFIXES:
            freed += path.stat().st_size
            path.unlink()
    return freed


def run(a):
    """Train and evaluate one run, skipping finished stages. Raises on failure."""
    train, evaluate, out, meta = build(a)
    print('RUN:', out, flush=True)
    if a.items_per_task:
        data_dir = Path(meta['data_dir'])
        if a.dry_run:
            print('SUBSET:', data_dir)
        else:
            build_subset(a.upstream.resolve() / DATASET_PATHS[a.dataset], data_dir,
                         a.n_tasks, a.items_per_task, a.subset_seed, a.task_offset)
    done = stages_done(out)
    for stage, command in (('train', train), ('evaluate', evaluate)):
        if a.stage not in (stage, 'all'):
            continue
        if stage == 'train' and 'train' in done:
            print('= training already finished', flush=True)
            continue
        if stage == 'evaluate' and results_path(out, a.seed).is_file():
            print('= evaluation already finished', flush=True)
            continue
        print('$', shlex.join(command), flush=True)
        if a.dry_run:
            continue
        out.mkdir(parents=True, exist_ok=True)
        (out / 'manifest.json').write_text(json.dumps(meta, indent=2) + '\n')
        t0 = time.monotonic()
        subprocess.run(command, cwd=a.upstream.resolve(), env=environment(a, out, stage),
                       check=True)
        with (out / 'stages.jsonl').open('a') as handle:
            handle.write(json.dumps({'stage': stage, 'wall_seconds': time.monotonic() - t0})
                         + '\n')
    if a.drop_weights and not a.dry_run and results_path(out, a.seed).is_file():
        freed = drop_weights(out)
        if freed:
            print(f'= deleted {freed / 2**30:.1f} GiB of checkpoint weights', flush=True)
    return out


def main():
    a = parser().parse_args()
    if a.dataset == 'real_qa':
        print('NOTE: the Real-QA stream was filtered against Qwen3-4B-Base, not re-filtered.')
    run(a)


if __name__ == '__main__':
    main()
