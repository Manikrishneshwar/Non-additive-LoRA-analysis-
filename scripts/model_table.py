#!/usr/bin/env python3
"""Compare the Qwen3 base models: size, LoRA parameters, memory fit, and plan cost.

    python scripts/model_table.py
    python scripts/model_table.py --limit-gib 20

Sizes and parameter counts are arithmetic on each model's config. Memory and hours
are rough, UNMEASURED estimates (see scripts/model_dims.py and scripts/make_grid.py).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.cost_table import totals  # noqa: E402
from scripts.make_grid import PLATFORMS, estimate_hours  # noqa: E402
from scripts.model_dims import (MODEL_DIMS, activation_mib_per_token, dense_update_gib,  # noqa: E402
                                lora_params, max_full_rank, nonembedding_params,
                                orthogonal_params, relative_speed, rough_peak_gib,
                                total_params, weights_gib)

BATCHES = [('Symbol-QA-sized batch (8 x 40 tokens)', 320),
           ('typical Real-QA batch (8 x 150)', 1200),
           ('worst case (8 x 384)', 3072)]


def rows(limit_gib=20.0):
    slice_speed = PLATFORMS['skipjack']['speed']
    out = []
    for model, d in MODEL_DIMS.items():
        plan = sum(h for _, h in totals('tiny', seeds=2, model=model))
        sweep = sum(h for label, h in totals('tiny', seeds=2, model=model)
                    if label.startswith(('Additive r=1', 'Sparse g=')))
        anchored = estimate_hours('si_sd_replay', 'additive', 5, 6, model=model)
        out.append(dict(
            model=model, hf=d['hf'], layers=d['layers'], hidden=d['hidden'],
            nonemb_b=nonembedding_params(model) / 1e9, total_b=total_params(model) / 1e9,
            weights=weights_gib(model), lora8_m=lora_params(model, 8) / 1e6,
            orth8_m=orthogonal_params(model, 8) / 1e6, dense=dense_update_gib(model),
            full_rank=max_full_rank(model), per_token=activation_mib_per_token(model),
            peaks=[rough_peak_gib(model, t) for _, t in BATCHES],
            speed=relative_speed(model), plan=plan, sweep=sweep,
            anchored_slice_min=anchored * slice_speed * 60,
            slice_hours=plan * slice_speed, wall_two_slices=plan * slice_speed / 2,
            fits=[rough_peak_gib(model, t) <= limit_gib for _, t in BATCHES]))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--limit-gib', type=float, default=20.0, help='GPU memory per job')
    a = p.parse_args()
    data = rows(a.limit_gib)
    names = [r['model'] for r in data]
    print(f'{"":46s}' + ''.join(f'{n:>14s}' for n in names))

    def line(label, fmt, key):
        print(f'{label:46s}' + ''.join(f'{fmt.format(r[key]):>14s}' for r in data))

    line('layers', '{}', 'layers')
    line('hidden size', '{}', 'hidden')
    line('total parameters (B)', '{:.2f}', 'total_b')
    line('bf16 weights (GiB)', '{:.1f}', 'weights')
    line('LoRA r=8 trainable (M)', '{:.1f}', 'lora8_m')
    line('orthogonal r=8 trainable (M)', '{:.1f}', 'orth8_m')
    line('old dense-update route, fp32 (GiB)', '{:.1f}', 'dense')
    line('largest multiplicative update rank', '{}', 'full_rank')
    line('activations + logits per token (MiB, rough)', '{:.2f}', 'per_token')
    for i, (label, _) in enumerate(BATCHES):
        cells = ''.join(f'{r["peaks"][i]:.1f} GiB{" " if r["fits"][i] else "!"}'.rjust(14)
                        for r in data)
        print(f'{"rough peak, " + label:46s}' + cells)
    print(f'  (! = over {a.limit_gib:g} GiB)')
    line('speed vs 4B (guess)', '{:.2f}', 'speed')
    line('one anchored 5-task run on a slice (min)', '{:.0f}', 'anchored_slice_min')
    line('tiny plan, full-A100 hours', '{:.1f}', 'plan')
    line('  of which sparse rank sweep + controls', '{:.1f}', 'sweep')
    line('tiny plan, Skipjack slice-hours', '{:.0f}', 'slice_hours')
    line('tiny plan, wall-clock on 2 slices (h)', '{:.0f}', 'wall_two_slices')


if __name__ == '__main__':
    main()
