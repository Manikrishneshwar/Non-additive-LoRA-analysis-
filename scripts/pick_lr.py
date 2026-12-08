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

Acquisition gate (opt-in, --min-acq; proposed by the hadamard owner 2026-12-03, not yet a
team rule): with --min-acq X, a rate whose pooled immediate acquisition
(accuracy on the task just trained) is below X cannot be picked, because a rate at
which the adapter does not learn has nothing to retain, and "0.00 vs 0.01" is not a tie
in any useful sense. If no rate passes, there is no pick and the script asks to extend the
sweep upward; if only the highest rate passes, it is picked and the sweep is extended
too. Off by default, so the pick is unchanged unless --min-acq is given. Suggested value 0.10
(MIN_ACQ); the hadamard LR watcher uses it.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

DEFAULT_LR = 5e-4
TIE = 0.02
MIN_ACQ = 0.10   # suggested --min-acq: pooled immediate acquisition a rate needs
FAMILY = ('operator', 'rank', 'group_size', 'top_k', 'model',
          # moment-gate settings (absent, i.e. None, for every other operator)
          'moment_beta', 'moment_penalty', 'moment_floor', 'moment_normalize')
CELL = ('dataset', 'method') + FAMILY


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
        r = json.loads(res.read_text())
        final = r.get('avg_final_accuracy')
        if final is not None:
            rows.append(dict(m, final=final, acq=r.get('avg_immediate_accuracy')))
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


def at_top_edge(scores, pick):
    """The next rate to try (double the top) if the pick is the highest rate tried and
    strictly beats the others; None otherwise. The same rule for every operator."""
    top = max(scores)
    if pick != top or len(scores) < 2:
        return None
    rest = max(s for lr, s in scores.items() if lr != top)
    return top * 2 if scores[top] - rest > TIE else None


def next_step(scores, acq, min_acq=0.0):
    """scores, acq: {lr: pooled final retention / immediate acquisition}.
    Returns (pick or None, rate to extend to or None). With ``min_acq`` > 0, rates below it
    (or with unknown acquisition) are not eligible; with 0 (default) the gate is off."""
    top = max(scores)
    eligible = scores if min_acq <= 0 else {
        lr: s for lr, s in scores.items() if acq.get(lr) is not None and acq[lr] >= min_acq}
    if not eligible:
        return None, top * 2
    pick, _ = choose(eligible)
    if pick == top and (len(eligible) == 1 or at_top_edge(eligible, pick)):
        return pick, top * 2
    return pick, None


def summarize(rows, field='final'):
    cells = defaultdict(lambda: defaultdict(list))
    families = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get(field) is None:
            continue
        cells[tuple(r.get(k) for k in CELL)][r['lr']].append(r[field])
        families[tuple(r.get(k) for k in FAMILY)][r['lr']].append(r[field])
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
    p.add_argument('--json', action='store_true',
                   help='print one JSON object per arm family instead of the report (for scripts)')
    p.add_argument('--min-acq', type=float, default=0.0,
                   help=f'acquisition gate: rates with pooled immediate acquisition below this '
                        f'are not eligible (default 0 = off; suggested {MIN_ACQ})')
    a = p.parse_args()
    rows = load(a.root, a.methods)
    if not rows:
        raise SystemExit(f'no finished dev-task runs (task_offset > 0) under {a.root}')
    cells, families = summarize(rows)
    _, fam_acq = summarize(rows, 'acq')
    if a.json:
        for fam, scores in sorted(families.items(), key=str):
            acq = fam_acq.get(fam, {})
            pick, edge = next_step(scores, acq, a.min_acq)
            print(json.dumps(dict(zip(FAMILY, fam), pick=pick, extend=edge,
                                  retention={str(k): v for k, v in sorted(scores.items())},
                                  acquisition={str(k): v for k, v in sorted(acq.items())})))
        return
    print('per dataset and setting (final retention by learning rate):')
    for cell, scores in sorted(cells.items(), key=str):
        dataset, method, operator, rank, group, top_k, model = cell[:7]
        label = f'{dataset:9s} {method:18s} {operator} r{rank} g{group}k{top_k}{gate_label(cell[7:])}'
        print(f'  {label:58s}' + '  '.join(f'{lr:g}: {s:.3f}' for lr, s in sorted(scores.items())))
    print('\nper arm family, pooled over datasets and settings:')
    for fam, scores in sorted(families.items(), key=str):
        operator, rank, group, top_k, model = fam[:5]
        acq = fam_acq.get(fam, {})
        pick, edge = next_step(scores, acq, a.min_acq)
        if pick is None:
            note = f'  -> no pick: no rate reaches acquisition {a.min_acq:.2f}'
        else:
            eligible = {lr: s for lr, s in scores.items() if acq.get(lr, -1) >= a.min_acq} if a.min_acq > 0 else scores
            tied = choose(eligible)[1]
            note = f'  -> use {pick:g}' + (
                '  (tie within 0.02: kept the paper\'s rate)' if tied and pick == DEFAULT_LR else
                '  (tie within 0.02)' if tied else '')
        print(f'  {operator} r{rank} g{group}k{top_k}{gate_label(fam[5:])} [{model}]: '
              + '  '.join(f'{lr:g}: {s:.3f}' for lr, s in sorted(scores.items())) + note)
        print('    immediate acquisition: '
              + '  '.join(f'{lr:g}: ' + ('n/a' if acq.get(lr) is None else f'{acq[lr]:.3f}')
                          for lr in sorted(scores)))
        if edge:
            print(f'    extend the sweep with --lrs {edge:g} (spec 7.4) '
                  'and pick again')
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
