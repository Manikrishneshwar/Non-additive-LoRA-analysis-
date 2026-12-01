#!/usr/bin/env python3
"""Use ComposeCL's official train/eval scripts without changing its internals.

Examples from repo root:
    python scripts/run_experiment.py --method vanilla --operator additive --n-tasks 10 --dry-run
    python scripts/run_experiment.py --method si_sd_replay_merge --operator polynomial --n-tasks 10
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_UPSTREAM = ROOT / 'third_party' / 'compose-cl'
DATASET_PATHS = {
    'symbol_qa': 'data/synthetic_qa/symbol_qa',
    'llm_qa': 'data/synthetic_qa/llm_qa',
    'real_qa': 'data/real_qa/qwen3_4b_base',
}
OPERATORS = ('additive', 'hadamard', 'polynomial', 'orthogonal',
             'moment', 'sparse', 'norm_preserving')
TARGETS = {
    'all': 'q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj',
    'attention': 'q_proj,k_proj,v_proj,o_proj',
    'mlp': 'gate_proj,up_proj,down_proj',
}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--upstream', type=Path, default=DEFAULT_UPSTREAM)
    p.add_argument('--dataset', choices=DATASET_PATHS, default='symbol_qa')
    p.add_argument('--method', default='vanilla',
                   help='ComposeCL official tag, e.g. vanilla, merge, si_sd_replay_merge, si_sd_replay')
    p.add_argument('--operator', choices=OPERATORS, default='additive')
    p.add_argument('--rank', type=int, default=32)
    p.add_argument('--alpha', type=int, default=None, help='default 2*rank')
    p.add_argument('--placement', choices=TARGETS, default='all')
    p.add_argument('--n-tasks', type=int, default=10)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--seed', type=int, default=41)
    p.add_argument('--stage', choices=['train', 'evaluate', 'all'], default='all')
    p.add_argument('--output-root', type=Path, default=ROOT/'runs')
    p.add_argument('--model', default='Qwen/Qwen3-4B-Base')
    p.add_argument('--poly-lambda', type=float, default=0.25)
    p.add_argument('--group-size', type=int, default=2)
    p.add_argument('--top-k', type=int, default=1)
    p.add_argument('--dry-run', action='store_true')
    return p


def validate(a, method_flags):
    if a.rank < 1 or a.n_tasks < 1 or a.epochs < 1:
        raise ValueError('rank, n-tasks and epochs must be positive')
    merge = '--merge_lora_per_task' in method_flags
    if a.operator in ('orthogonal', 'moment') and not merge:
        raise ValueError(f'{a.operator} currently requires a merged-LoRA method '
                         '(prototype state/serialization is not implemented for shared LoRA)')
    if a.operator == 'sparse' and merge:
        raise ValueError('Input-dependent sparse routing cannot be statically merged; use shared LoRA')
    if a.operator == 'sparse':
        if a.rank % a.group_size != 0:
            raise ValueError('rank must be divisible by group size')
        if not 1 <= a.top_k <= a.rank // a.group_size:
            raise ValueError('top-k out of bounds')
    if '--olora' in method_flags and a.operator != 'additive':
        raise ValueError('Official O-LoRA uses custom linear layers and is not compatible with this PEFT bridge')
    if '--merge_lora_osrm' in method_flags and a.operator != 'additive':
        raise ValueError('Sequential OSRM is reserved for unchanged paper baselines')


def commands(a, upstream):
    sys.path.insert(0, str(upstream))
    try:
        from experiments.methods import paper_methods
        registry = paper_methods(a.dataset)
    finally:
        sys.path.remove(str(upstream))
    if a.method not in registry:
        raise ValueError(f'unknown paper method: {a.method}. Known: {sorted(registry)}')
    flags = registry[a.method]
    validate(a, flags)
    alpha = a.alpha if a.alpha is not None else 2*a.rank
    run_key = f'{a.dataset}/{a.method}/{a.operator}/r{a.rank}_{a.placement}/seed_{a.seed}'
    out = a.output_root.resolve() / run_key
    checkpoint_parent = out/'checkpoints'
    result_parent = out/'results'
    common = [
        '--model', a.model, '--data_dir', str(upstream/DATASET_PATHS[a.dataset]),
        '--n_tasks', str(a.n_tasks), '--seed', str(a.seed),
        '--lr','5e-4', '--epochs',str(a.epochs), '--batch_size','8',
        '--grad_accum','1', '--max_seq_len','384',
        '--lora_r',str(a.rank), '--lora_alpha',str(alpha), '--lora_dropout','0.05',
        '--lora_target_modules', TARGETS[a.placement],
        '--weight_decay','0.01','--warmup_frac','0.05','--boxed_answers',
    ]
    train = [sys.executable, str(upstream/'train.py'), *common,
             '--output_dir',str(checkpoint_parent),*flags]
    evaluate = [sys.executable,str(upstream/'evaluate.py'),
                '--model',a.model,'--data_dir',str(upstream/DATASET_PATHS[a.dataset]),
                '--checkpoint_dir',str(checkpoint_parent),
                '--output_dir',str(result_parent),
                '--n_tasks',str(a.n_tasks),'--seed',str(a.seed),
                '--gen_batch_size','256','--max_new_tokens','256','--boxed_answers']
    if '--replay_token' in flags:
        evaluate.append('--replay_token')
    # No automatic checkpoint pruning; retain trajectory for diagnostic plots.
    metadata = {
        'paper':'arXiv:2609.06986', 'upstream_revision_expected':
        '6139ba35d8fe14a21a0a7ec8ebfa15e0ddd3df30',
        'dataset':a.dataset,'method':a.method,'operator':a.operator,
        'rank':a.rank,'alpha':alpha,'placement':a.placement,
        'n_tasks':a.n_tasks,'epochs':a.epochs,'seed':a.seed,
        'flags':flags,'target_modules':TARGETS[a.placement],
        'poly_lambda':a.poly_lambda, 'group_size':a.group_size,'top_k':a.top_k,
        'not_paper_method': a.operator != 'additive',
    }
    return train,evaluate,out,metadata


def main():
    a = parser().parse_args()
    upstream = a.upstream.resolve()
    if not (upstream/'experiments'/'methods.py').is_file():
        raise SystemExit('Official ComposeCL not found. First run: bash scripts/bootstrap_upstream.sh')
    train,evaluate,out,meta = commands(a, upstream)
    env = os.environ.copy()
    existing = env.get('PYTHONPATH','')
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT/'hooks'),str(ROOT),str(upstream),existing])
    env.update({
        'COMPOSE_LORA_OPERATOR':a.operator,
        'COMPOSE_POLY_LAMBDA':str(a.poly_lambda),
        'COMPOSE_GROUP_SIZE':str(a.group_size),
        'COMPOSE_TOP_K':str(a.top_k),
        'TOKENIZERS_PARALLELISM':'false',
    })
    print('RUN:', out)
    for stage,command in [('train',train),('evaluate',evaluate)]:
        if a.stage not in (stage,'all'):
            continue
        print('$',shlex.join(command),flush=True)
        if not a.dry_run:
            out.mkdir(parents=True,exist_ok=True)
            (out/'manifest.json').write_text(json.dumps(meta,indent=2)+'\n')
            t0=time.monotonic()
            subprocess.run(command,cwd=upstream,env=env,check=True)
            with (out/'stages.jsonl').open('a') as f:
                f.write(json.dumps({'stage':stage,'wall_seconds':time.monotonic()-t0})+'\n')
    if a.dry_run:
        print('DRY RUN ONLY: no training/evaluation executed')

if __name__=='__main__':
    main()
