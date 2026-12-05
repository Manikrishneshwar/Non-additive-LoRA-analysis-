#!/usr/bin/env python3
"""Summaries for the orthogonal arm.

    python -m ortho.report lr        [runs]   # learning rate per arm and method (dev tasks)
    python -m ortho.report compare   [runs]   # orth_r8 vs merged add_r8 / add_r4 (report tasks)
    python -m ortho.report geometry  [runs]   # orth_stats.jsonl per run and task

lr: the team's rule (scripts/pick_lr.py): best mean final retention over the datasets on
the dev tasks, ties within 0.02 keep 5e-4, chosen separately per training method (the
sparse owner found anchored runs prefer a higher rate than plain ones). It also warns when
the pick sits at the edge of the grid that was run.

compare: per (dataset, seed) pairs, the difference in final retention, immediate accuracy
and forgetting between orth_r8 and each control with the same method and micro-batch. With
30 items per dataset, differences of a few points are within noise; read the spread.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.pick_lr import choose  # noqa: E402

MERGED = ('merge', 'si_sd_replay_merge')
METRICS = ('avg_final_accuracy', 'avg_immediate_accuracy', 'avg_forgetting')


def arm_of(m):
    return f"{'orth' if m['operator'] == 'orthogonal' else 'add'}_r{m['rank']}"


def load(root):
    """One row per finished merged run (orthogonal or additive): manifest + metrics."""
    rows = []
    for manifest in sorted(Path(root).rglob('manifest.json')):
        try:
            m = json.loads(manifest.read_text())
        except ValueError:
            continue
        if m.get('method') not in MERGED or m.get('operator') not in ('orthogonal', 'additive'):
            continue
        res = manifest.parent / 'results' / f'seed_{m["seed"]}' / 'results.json'
        if not res.is_file():
            continue
        r = json.loads(res.read_text())
        row = dict(m, arm=arm_of(m), micro_batch=m.get('micro_batch', 8),
                   run_dir=str(manifest.parent))
        row.update({k: r.get(k) for k in METRICS})
        rows.append(row)
    return rows


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def report_lr(rows):
    dev = [r for r in rows if r.get('task_offset')]
    if not dev:
        print('no finished dev-task runs (tiers lr / lr_controls)')
        return
    groups = defaultdict(lambda: defaultdict(list))
    for r in dev:
        groups[(r['arm'], r['method'], r['micro_batch'], r['model'])][r['lr']].append(r)
    print('learning rate per arm and method (dev tasks 50-54, mean final retention over '
          'datasets; ties within 0.02 keep 5e-4)')
    for (arm, method, micro, model), by_lr in sorted(groups.items(), key=str):
        scores = {lr: mean(x['avg_final_accuracy'] for x in runs) for lr, runs in by_lr.items()}
        acq = {lr: mean(x['avg_immediate_accuracy'] for x in runs) for lr, runs in by_lr.items()}
        datasets = {lr: len({x['dataset'] for x in runs}) for lr, runs in by_lr.items()}
        pick, tied = choose(scores)
        notes = []
        if tied:
            notes.append('tie')
        if len(scores) > 1 and pick in (min(scores), max(scores)) and not tied:
            notes.append('AT THE EDGE of the grid: consider one more rate beyond it')
        if len(set(datasets.values())) > 1 or max(datasets.values()) < 3:
            notes.append(f'datasets per rate: {datasets}')
        print(f'  {arm:8s} {method:19s} ub{micro}: '
              + '  '.join(f'{lr:g}: final {s:.3f} / acq {acq[lr]:.3f}'
                          for lr, s in sorted(scores.items()))
              + f'  -> use {pick:g}' + (f"  ({'; '.join(notes)})" if notes else ''))


def report_compare(rows):
    # report runs only: the dev tasks (task_offset) and the 2-task smoke runs are left out
    rep = [r for r in rows if not r.get('task_offset') and r['n_tasks'] == 5]
    orth = [r for r in rep if r['arm'] == 'orth_r8']
    if not orth:
        print('no finished orth_r8 report runs (tier main)')
        return
    index = {(r['arm'], r['method'], r['micro_batch'], r['dataset'], r['seed'], r['n_tasks'],
              r.get('items_per_task'), r['model']): r for r in rep}
    for method in MERGED:
        mine = [r for r in orth if r['method'] == method]
        if not mine:
            continue
        print(f'\n== {method} (orth_r8 at lr {sorted({r["lr"] for r in mine})})')
        print('  orth_r8 alone: ' + ', '.join(
            f'{k.replace("avg_", "")} {mean(r[k] for r in mine):.3f}' for k in METRICS)
            + f'  ({len(mine)} runs)')
        for control in ('add_r8', 'add_r4'):
            pairs = []
            for r in mine:
                key = (control, method, r['micro_batch'], r['dataset'], r['seed'], r['n_tasks'],
                       r.get('items_per_task'), r['model'])
                if key in index:
                    pairs.append((r, index[key]))
            if not pairs:
                print(f'  vs {control}: no matching control runs (same dataset, seed, '
                      'micro-batch, items and model)')
                continue
            print(f'  vs {control} (lr {sorted({c["lr"] for _, c in pairs})}), '
                  f'{len(pairs)} paired runs, orth - control:')
            for k in METRICS:
                diffs = [o[k] - c[k] for o, c in pairs if o[k] is not None and c[k] is not None]
                if diffs:
                    print(f'    {k.replace("avg_", ""):20s} mean {mean(diffs):+.3f}  '
                          f'min {min(diffs):+.3f}  max {max(diffs):+.3f}  '
                          f'wins/ties/losses {sum(d > 0 for d in diffs)}/'
                          f'{sum(d == 0 for d in diffs)}/{sum(d < 0 for d in diffs)}')
            for o, c in sorted(pairs, key=lambda p: (p[0]['dataset'], p[0]['seed'])):
                print(f"      {o['dataset']:10s} s{o['seed']}: final {o['avg_final_accuracy']:.3f}"
                      f" vs {c['avg_final_accuracy']:.3f}")


def report_geometry(root):
    paths = sorted(Path(root).rglob('orth_stats.jsonl'))
    if not paths:
        print('no orth_stats.jsonl found (written at each merge of an orthogonal run)')
        return
    for path in paths:
        print(f'\n{path.parent}')
        print('  task  modules  rotation |Q-I|_F mean/max   |dW|/|W| mean/max    '
              'orth error max   row-norm drift max')
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            s = rec['summary']
            print(f"  {rec['merge_index']:4d}  {s['n_modules']:7d}  "
                  f"{s.get('rotation_fro_mean', 0):10.4f} / {s.get('rotation_fro_max', 0):8.4f}"
                  f"   {s.get('delta_rel_mean', 0):8.5f} / {s.get('delta_rel_max', 0):8.5f}"
                  f"   {s.get('orth_error_max', 0):12.2e}   {s.get('rownorm_drift_max_max', 0):10.2e}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('what', choices=['lr', 'compare', 'geometry'])
    p.add_argument('root', nargs='?', type=Path, default=ROOT / 'runs')
    a = p.parse_args()
    if a.what == 'geometry':
        report_geometry(a.root)
    elif a.what == 'lr':
        report_lr(load(a.root))
    else:
        report_compare(load(a.root))


if __name__ == '__main__':
    main()
