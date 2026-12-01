#!/usr/bin/env python3
"""Estimated full-A100 hours per operator for one scale (UNMEASURED; make_grid's model).

    python scripts/cost_table.py --scale tiny --seeds 2
    python scripts/cost_table.py --scale mid --datasets symbol_qa --seeds 3

Settings per operator follow what each can run: shared operators (sparse) use the
shared methods, orthogonal and moment-gated are merged only, additive,
multiplicative (hadamard) and polynomial run in both allocations. Multiply by the
platform speed factor (Skipjack slice: ~3.5) for hours on that hardware.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.make_grid import DATASET_ITEMS, DEFAULT_TASKS, SCALES, estimate_hours  # noqa: E402
from scripts.model_dims import DEFAULT_MODEL_KEY, MODEL_DIMS  # noqa: E402

SHARED = ['vanilla', 'si_sd_replay']
MERGED = ['merge', 'si_sd_replay_merge']
PLAN = [  # label, operator, methods it supports, number of rank settings run
    ('Additive r=8 (base)', 'additive', SHARED + MERGED, 1),
    ('Additive r=1, 2, 4 (controls)', 'additive', SHARED, 3),
    ('Sparse g=1, 2, 4 (top-1)', 'sparse', SHARED, 3),
    ('Hadamard (multiplicative)', 'hadamard', SHARED + MERGED, 1),
    ('Polynomial', 'polynomial', SHARED + MERGED, 1),
    ('Orthogonal (r=8)', 'orthogonal', MERGED, 1),
    ('Moment-gated', 'moment', MERGED, 1),
    # orthogonal r=8 trains 7.7 M parameters, so additive r=4 (8.3 M), merged, is its match.
    # Ranks are capped at 8: nothing runs at r=16 or r=32.
    ('Additive r=4, merged (orthogonal control)', 'additive', MERGED, 1),
]


def totals(scale='tiny', datasets=tuple(DATASET_ITEMS), seeds=2, n_tasks=DEFAULT_TASKS,
           model=DEFAULT_MODEL_KEY):
    """[(label, A100-hours for all datasets and seeds)] in PLAN order."""
    k = SCALES[scale]['items']
    rows = []
    for label, operator, methods, arms in PLAN:
        total = 0.0
        for dataset in datasets:
            items = min(k, DATASET_ITEMS[dataset]) if k else DATASET_ITEMS[dataset]
            total += sum(estimate_hours(m, operator, n_tasks, items, model)
                         for m in methods) * seeds * arms
        rows.append((label, total))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--scale', choices=SCALES, default='tiny')
    p.add_argument('--datasets', nargs='+', choices=DATASET_ITEMS, default=list(DATASET_ITEMS))
    p.add_argument('--seeds', type=int, default=2)
    p.add_argument('--n-tasks', type=int, default=DEFAULT_TASKS)
    p.add_argument('--model', choices=MODEL_DIMS, default=DEFAULT_MODEL_KEY)
    a = p.parse_args()
    rows = totals(a.scale, a.datasets, a.seeds, a.n_tasks, a.model)
    for label, hours in rows:
        print(f'{label:34s} {hours:6.1f} A100-h')
    grand = sum(h for _, h in rows)
    print(f'{"TOTAL":34s} {grand:6.1f} A100-h   ({grand * 1.5:.1f} with a 50% buffer; '
          f'x3.5 = {grand * 3.5:.0f} Skipjack slice-hours)')


if __name__ == '__main__':
    main()
