#!/usr/bin/env python3
"""Realized rank of trained LoRA updates (singular values of the dense update dW).

    python scripts/realized_rank.py runs/symbol_qa/vanilla/hadamard/r8_all_qwen3-1.7b-base_T5_n6/seed_41
    python scripts/realized_rank.py <run_dir> --tasks 4 --modules q_proj down_proj --layers 0 13 27

Nominal rank is a ceiling (spec 5.3): additive r, hadamard full, polynomial r(r+3)/2. This
measures what training actually produced. For every saved adapter checkpoint
(``checkpoints/seed_<s>/after_task_<t>/adapter_model.safetensors``) and every adapted module it
rebuilds dW with the same operator algebra as training (adapter_ops.operators.adapter_delta),
against the frozen base weight W, and reports:

* numerical rank: singular values above ``tol * s_max`` (default tol 1e-3),
* energy rank: smallest k holding 90% / 99% of sum(s^2),
* effective rank (Roy & Vetterli 2007): exp(entropy of s / sum(s)),
* stable rank: sum(s^2) / s_max^2.

Shared runs only: there W is the base model for every task. Merged runs fold each adapter into
the weights and save a full model, so their per-task adapter is not on disk (it is computed only
if a run directory still holds adapter checkpoints). Works on CPU; float32 SVDs of up to
2048 x 6144 take a few seconds each, so restrict --layers / --modules for a quick look.
Writes ``realized_rank.json`` into the run directory (or --output).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from adapter_ops.operators import adapter_delta  # noqa: E402

DENSE_OPERATORS = ('additive', 'hadamard', 'polynomial', 'norm_preserving')
KEY = re.compile(r'layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.lora_([AB])\.weight$')


def rank_stats(s: torch.Tensor, tol: float = 1e-3) -> dict:
    """Rank summaries of a vector of singular values (any order)."""
    s = s.double().sort(descending=True).values
    top = float(s[0]) if s.numel() else 0.0
    if top == 0.0:
        return dict(numerical=0, energy90=0, energy99=0, effective=0.0, stable=0.0, s_max=0.0)
    energy = (s ** 2).cumsum(0) / (s ** 2).sum()
    p = s / s.sum()
    p = p[p > 0]
    return dict(
        numerical=int((s > tol * top).sum()),
        energy90=int((energy < 0.90).sum()) + 1,
        energy99=int((energy < 0.99).sum()) + 1,
        effective=float(torch.exp(-(p * p.log()).sum())),
        stable=float((s ** 2).sum() / top ** 2),
        s_max=top,
    )


def update_singular_values(W, A, B, scale, operator, polynomial_lambda=0.25):
    if operator not in DENSE_OPERATORS:
        raise ValueError(f'{operator}: realized rank is implemented for {DENSE_OPERATORS}')
    dW = adapter_delta(W.float(), A.float(), B.float(), scale, operator,
                       polynomial_lambda=polynomial_lambda)
    return torch.linalg.svdvals(dW.float())


def base_weight_loader(model_id):
    """Return f(layer, module) -> base weight, reading only the needed safetensors tensors."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    folder = Path(snapshot_download(model_id, local_files_only=True,
                                    allow_patterns=['*.safetensors', '*.json']))
    index = folder / 'model.safetensors.index.json'
    if index.is_file():
        weight_map = json.loads(index.read_text())['weight_map']
    else:
        with safe_open(str(folder / 'model.safetensors'), 'pt') as f:
            weight_map = {k: 'model.safetensors' for k in f.keys()}

    def load(layer, module):
        group = 'self_attn' if module.endswith(('q_proj', 'k_proj', 'v_proj', 'o_proj')) else 'mlp'
        name = f'model.layers.{layer}.{group}.{module}.weight'
        with safe_open(str(folder / weight_map[name]), 'pt') as f:
            return f.get_tensor(name)
    return load


def adapter_factors(path):
    """{(layer, module): (A, B)} from one adapter_model.safetensors."""
    from safetensors.torch import load_file
    found = {}
    for key, tensor in load_file(str(path)).items():
        m = KEY.search(key)
        if m:
            layer, module, which = int(m.group(1)), m.group(2), m.group(3)
            found.setdefault((layer, module), {})[which] = tensor
    return {k: (v['A'], v['B']) for k, v in found.items() if 'A' in v and 'B' in v}


def analyze(run_dir: Path, tasks=None, modules=None, layers=None, tol=1e-3, load_base=None):
    manifest = json.loads((run_dir / 'manifest.json').read_text())
    operator = manifest['operator']
    scale = manifest['alpha'] / manifest['rank']
    lam = manifest.get('poly_lambda', 0.25)
    load_base = load_base or base_weight_loader(manifest['model'])
    ckpts = sorted(run_dir.glob('checkpoints/seed_*/after_task_*/adapter_model.safetensors'),
                   key=lambda p: int(p.parent.name.rsplit('_', 1)[1]))
    if not ckpts:
        raise SystemExit(f'no adapter checkpoints under {run_dir}/checkpoints (merged runs save '
                         'full models, not adapters; see the docstring)')
    out = dict(run_dir=str(run_dir), operator=operator, rank=manifest['rank'], scale=scale,
               tol=tol, tasks={})
    base_cache = {}
    for ckpt in ckpts:
        task = int(ckpt.parent.name.rsplit('_', 1)[1])
        if tasks is not None and task not in tasks:
            continue
        rows = []
        for (layer, module), (A, B) in sorted(adapter_factors(ckpt).items()):
            if (modules and module not in modules) or (layers and layer not in layers):
                continue
            W = base_cache.get((layer, module))
            if W is None:
                W = base_cache[(layer, module)] = load_base(layer, module)
            s = update_singular_values(W, A, B, scale, operator, lam)
            rows.append(dict(layer=layer, module=module, shape=list(W.shape),
                             **rank_stats(s, tol), top_singular_values=s[:16].tolist()))
        out['tasks'][task] = dict(
            checkpoint=str(ckpt), modules=rows,
            mean={k: sum(r[k] for r in rows) / len(rows)
                  for k in ('numerical', 'energy90', 'energy99', 'effective', 'stable')} if rows
            else {})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run_dirs', type=Path, nargs='+',
                   help='run directories (the ones holding manifest.json)')
    p.add_argument('--tasks', type=int, nargs='+', default=None,
                   help='task checkpoints to analyse (default: all)')
    p.add_argument('--modules', nargs='+', default=None, help='e.g. q_proj down_proj')
    p.add_argument('--layers', type=int, nargs='+', default=None)
    p.add_argument('--tol', type=float, default=1e-3,
                   help='numerical rank threshold, relative to the top singular value')
    p.add_argument('--output', type=Path, default=None,
                   help='JSON path (default: <run_dir>/realized_rank.json; only with one run)')
    a = p.parse_args()
    for run_dir in a.run_dirs:
        res = analyze(run_dir, set(a.tasks) if a.tasks else None, a.modules, a.layers, a.tol)
        dest = a.output if a.output and len(a.run_dirs) == 1 else run_dir / 'realized_rank.json'
        dest.write_text(json.dumps(res, indent=2) + '\n')
        print(f"{res['operator']} r{res['rank']}  {run_dir}")
        for task, info in res['tasks'].items():
            m = info['mean']
            if m:
                print(f"  after task {task}: {len(info['modules'])} modules; mean numerical rank "
                      f"{m['numerical']:.1f}, 90%/99% energy {m['energy90']:.1f}/{m['energy99']:.1f}, "
                      f"effective {m['effective']:.1f}, stable {m['stable']:.2f}")
        print(f'  -> {dest}')


if __name__ == '__main__':
    main()
