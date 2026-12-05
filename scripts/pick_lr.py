#!/usr/bin/env python3
"""Choose a learning rate per arm from the dev-task runs (the `lr` tier).

    python scripts/pick_lr.py runs

Looks at finished runs whose manifest has task_offset > 0 (tasks we never report on),
groups the runs that differ only in learning rate (same dataset, method, operator, rank,
group size, top-k, model), and compares final retention (avg_final_accuracy). It then
pools each arm family over datasets and methods and names a learning rate. Differences
within 0.02 count as ties and the paper's 5e-4 wins ties, so a noisy 30-item score does
not move us off the default. With 30 items per dataset this is a coarse screen, not a fine
tune: if the pooled scores differ by less than the tie width it says so.

    python scripts/pick_lr.py runs --methods merge si_sd_replay_merge

restricts the pool to the merged settings (the `lr_merged` tier), so the merged base and
moment-gated get a rate chosen on merged runs only. Moment-gate settings are part of the
arm family, so a non-default gate ablation is never pooled with the spec's gates.

Runs with gradient accumulation (--micro-batch, e.g. anchored runs on a 20 GB slice) see the
same 8 sequences per step, so they pool into their arm family like batch-8 runs; they are
kept apart per dataset and setting (manifests without the field count as batch 8).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

DEFAULT_LR = 5e-4
TIE = 0.02
FAMILY = ('operator', 'rank', 'group_size', 'top_k', 'model',
          # moment-gate settings (absent, i.e. None, for every other operator)
          'moment_beta', 'moment_penalty', 'moment_floor', 'moment_normalize')
CELL = ('dataset', 'method') + FAMILY + ('micro_batch',)
BATCH = 8


def load(root, methods=None):
    """One row per finished dev-task run: manifest fields plus avg_final_accuracy."""
    rows = []
    for manifest in sorted(Path(root).rglob('manifest.json')):
        m = json.loads(manifest.read_text())
        if not m.get('task_offset'):
            continue
        if methods and m.get('method') not in methods:
            continue
        res = manifest.parent / 'results' / f'seed_{m["seed"]}' / 'results.json'
        if not res.is_file():
            continue
        final = json.loads(res.read_text()).get('avg_final_accuracy')
        if final is not None:
            row = dict(m, final=final)
            row.setdefault('micro_batch', BATCH)  # older manifests: the paper's batch of 8
            rows.append(row)
    return rows


def choose(scores, tie=TIE, default=DEFAULT_LR):
    """scores: {lr: mean final retention}. Best rate; ties within ``tie`` prefer the default."""
    best = max(scores.values())
    near = [lr for lr, s in scores.items() if best - s <= tie]
    pick = default if default in near else min(near)
    return pick, len(near) > 1


def gate_label(gate):
    """' (b0.95 p0.5 f0.05)' for a moment arm, '' for every other operator."""
    beta, penalty, floor, normalize = gate
    if beta is None:
        return ''
    return f' (b{beta:g} p{penalty:g} f{floor:g}{" norm" if normalize else ""})'


def summarize(rows):
    cells = defaultdict(lambda: defaultdict(list))
    families = defaultdict(lambda: defaultdict(list))
    for r in rows:
        cells[tuple(r.get(k) for k in CELL)][r['lr']].append(r['final'])
        families[tuple(r.get(k) for k in FAMILY)][r['lr']].append(r['final'])
    mean = lambda xs: sum(xs) / len(xs)
    cell_out = {c: {lr: mean(v) for lr, v in by.items()} for c, by in cells.items()}
    fam_out = {f: {lr: mean(v) for lr, v in by.items()} for f, by in families.items()}
    return cell_out, fam_out


def summarize_by_method(rows):
    """Like the family pool, but kept apart per training method (vanilla vs anchored).

    Pooling both methods can hide an interaction: anchoring (self-distillation and
    replay) starves at the 10 optimizer steps a 6-item task gets, so it can prefer a
    higher rate than vanilla does for the same operator.
    """
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[(r.get('method'),) + tuple(r.get(k) for k in FAMILY)][r['lr']].append(r['final'])
    return {g: {lr: sum(v) / len(v) for lr, v in by.items()} for g, by in groups.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('root', type=Path)
    p.add_argument('--methods', nargs='+', default=None,
                   help='only pool runs of these settings (e.g. merge si_sd_replay_merge)')
    a = p.parse_args()
    rows = load(a.root, a.methods)
    if not rows:
        raise SystemExit(f'no finished dev-task runs (task_offset > 0) under {a.root}')
    cells, families = summarize(rows)
    print('per dataset and setting (final retention by learning rate):')
    for cell, scores in sorted(cells.items(), key=str):
        dataset, method, operator, rank, group, top_k, model = cell[:7]
        micro = cell[11]
        accum = '' if micro == BATCH else f' ub{micro}'
        label = (f'{dataset:9s} {method:18s} {operator} r{rank} g{group}k{top_k}'
                 f'{gate_label(cell[7:11])}{accum}')
        print(f'  {label:58s}' + '  '.join(f'{lr:g}: {s:.3f}' for lr, s in sorted(scores.items())))
    print('\nper arm family, pooled over datasets and settings:')
    for fam, scores in sorted(families.items(), key=str):
        operator, rank, group, top_k, model = fam[:5]
        pick, tied = choose(scores)
        note = '  (tie within 0.02: kept the paper\'s rate)' if tied and pick == DEFAULT_LR else \
               '  (tie within 0.02)' if tied else ''
        print(f'  {operator} r{rank} g{group}k{top_k}{gate_label(fam[5:])} [{model}]: '
              + '  '.join(f'{lr:g}: {s:.3f}' for lr, s in sorted(scores.items()))
              + f'  -> use {pick:g}{note}')
    print('\nper arm family and method (the rate to use for each training method):')
    for grp, scores in sorted(summarize_by_method(rows).items(), key=str):
        method, operator, rank, group, top_k, model = grp[:6]
        pick, tied = choose(scores)
        note = '  (tie within 0.02)' if tied else ''
        print(f'  {method:18s} {operator} r{rank} g{group}k{top_k}{gate_label(grp[6:])}: '
              + '  '.join(f'{lr:g}: {s:.3f}' for lr, s in sorted(scores.items()))
              + f'  -> use {pick:g}{note}')


if __name__ == '__main__':
    main()
