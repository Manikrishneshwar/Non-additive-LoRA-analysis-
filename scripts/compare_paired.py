#!/usr/bin/env python3
"""Paired, per-item comparison of an operator against its control (spec 6.5).

    python scripts/compare_paired.py runs --variant hadamard:8 --control additive:8
    python scripts/compare_paired.py runs --variant hadamard:8 --variant-lr 1e-3 \\
        --control additive:8 --control-lr 5e-4 --methods vanilla si_sd_replay --csv results/had_vs_add.csv

Every method sees the same items (fixed subsets, same task order), so each item is scored
by both arms and we compare per item instead of comparing two noisy averages. For every
setting (method) it pairs the variant and the control run of each dataset and seed, takes
each item's correctness

* ``final``: at the last checkpoint (final retention, the primary metric), or
* ``immediate``: at the checkpoint right after the item's own task (acquisition),

from upstream's ``results.json`` ``detail_log``, and reports

* the mean paired difference (variant minus control, in accuracy points) per dataset and
  pooled over datasets, with a percentile bootstrap interval. Items are resampled within each
  dataset; an item's difference is averaged over seeds first, because seeds share items;
* wins / ties / losses over (item, seed) pairs: the variant right and the control wrong, etc;
* cost next to it: mean wall-clock hours (``stages.jsonl``) and peak reserved GPU memory
  (``mem_log.jsonl``) per arm. Compare cost only between runs on the same GPU type.

Only runs on report tasks are used (task_offset 0); learning-rate dev runs are ignored. If a
cell has runs at several learning rates, choose one with --variant-lr / --control-lr (the
rates pick_lr.py named). Comparisons are within one setting only: never shared against merged.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

CELL = ('dataset', 'method', 'seed', 'n_tasks', 'items_per_task', 'model', 'placement')


def parse_arm(text):
    """'hadamard:8' or 'sparse:8:2:1' -> dict(operator, rank[, group_size, top_k])."""
    parts = text.split(':')
    arm = {'operator': parts[0], 'rank': int(parts[1]) if len(parts) > 1 else 8}
    if len(parts) > 2:
        arm['group_size'], arm['top_k'] = int(parts[2]), int(parts[3])
    return arm


def matches(manifest, arm, lr):
    if any(manifest.get(k) != v for k, v in arm.items()):
        return False
    return lr is None or abs(float(manifest['lr']) - lr) < 1e-12


def load_runs(root):
    """Finished report-task runs: (manifest, results.json path, run dir)."""
    runs = []
    for manifest_path in sorted(Path(root).rglob('manifest.json')):
        m = json.loads(manifest_path.read_text())
        if m.get('task_offset'):
            continue
        res = manifest_path.parent / 'results' / f"seed_{m['seed']}" / 'results.json'
        if res.is_file():
            runs.append((m, res, manifest_path.parent))
    return runs


def item_correctness(results, metric='final'):
    """{(eval_task, item id): bool} from one results.json."""
    checkpoints = results['evaluated_checkpoints']
    last = max(checkpoints)
    out = {}
    for block in results['detail_log']:
        after, task = block['after_task'], block['eval_task']
        wanted = last if metric == 'final' else task
        if after != wanted:
            continue
        for rec in block['results']:
            out[(task, rec['id'])] = bool(rec['correct'])
    if metric == 'final' and not out:
        raise ValueError('results.json has no final-checkpoint detail')
    return out


def cost_of(run_dir):
    hours = sum(json.loads(line)['wall_seconds'] for line in
                (run_dir / 'stages.jsonl').read_text().splitlines() if line.strip()) / 3600 \
        if (run_dir / 'stages.jsonl').is_file() else None
    peak = None
    for log in run_dir.rglob('mem_log.jsonl'):
        for line in log.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            value = row.get('max_reserved_mb')
            if value is not None:
                peak = max(peak or 0, value)
    return hours, peak


def bootstrap(per_dataset, n_boot=2000, seed=0, alpha=0.05):
    """per_dataset: {dataset: [item differences]}. Pooled mean and percentile interval,
    resampling items within each dataset (every item weighs the same)."""
    rng = random.Random(seed)
    all_items = [d for diffs in per_dataset.values() for d in diffs]
    if not all_items:
        return None, None, None
    stats = []
    for _ in range(n_boot):
        total = n = 0
        for diffs in per_dataset.values():
            sample = [diffs[rng.randrange(len(diffs))] for _ in diffs]
            total += sum(sample)
            n += len(sample)
        stats.append(total / n)
    stats.sort()
    lo = stats[int(alpha / 2 * n_boot)]
    hi = stats[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return sum(all_items) / len(all_items), lo, hi


def pick_run(candidates, label, cell):
    if not candidates:
        return None
    if len(candidates) > 1:
        lrs = sorted({float(m['lr']) for m, _, _ in candidates})
        raise SystemExit(f'{label}: several runs for {dict(zip(CELL, cell))} at rates {lrs}; '
                         f'choose one with --{label}-lr')
    return candidates[0]


def compare(runs, variant, control, variant_lr=None, control_lr=None, methods=None,
            metric='final', n_boot=2000):
    sides = {'variant': defaultdict(list), 'control': defaultdict(list)}
    for m, res, run_dir in runs:
        cell = tuple(m.get(k) for k in CELL)
        if methods and m['method'] not in methods:
            continue
        if matches(m, variant, variant_lr):
            sides['variant'][cell].append((m, res, run_dir))
        elif matches(m, control, control_lr):
            sides['control'][cell].append((m, res, run_dir))
    by_method = defaultdict(lambda: dict(diffs=defaultdict(lambda: defaultdict(list)),
                                         wins=0, ties_right=0, ties_wrong=0, losses=0,
                                         pairs=[], cost=dict(variant=[], control=[]),
                                         missing=[]))
    for cell in sorted(set(sides['variant']) | set(sides['control']), key=str):
        v = pick_run(sides['variant'].get(cell, []), 'variant', cell)
        c = pick_run(sides['control'].get(cell, []), 'control', cell)
        info = dict(zip(CELL, cell))
        out = by_method[info['method']]
        if v is None or c is None:
            out['missing'].append((info, 'variant' if v is None else 'control'))
            continue
        cv = item_correctness(json.loads(v[1].read_text()), metric)
        cc = item_correctness(json.loads(c[1].read_text()), metric)
        if cv.keys() != cc.keys():
            raise SystemExit(f'item sets differ for {info}: not a paired comparison '
                             f'(different subsets or horizons?)')
        for key in cv:
            out['diffs'][info['dataset']][key].append(int(cv[key]) - int(cc[key]))
            if cv[key] and not cc[key]:
                out['wins'] += 1
            elif cc[key] and not cv[key]:
                out['losses'] += 1
            elif cv[key]:
                out['ties_right'] += 1
            else:
                out['ties_wrong'] += 1
        out['pairs'].append((info['dataset'], info['seed'], float(v[0]['lr']), float(c[0]['lr'])))
        out['cost']['variant'].append(cost_of(v[2]))
        out['cost']['control'].append(cost_of(c[2]))
    report = {}
    for method, out in by_method.items():
        per_dataset = {ds: [sum(s) / len(s) for s in items.values()]
                       for ds, items in out['diffs'].items()}
        rows = {}
        for ds, diffs in sorted(per_dataset.items()):
            rows[ds] = bootstrap({ds: diffs}, n_boot) + (len(diffs),)
        if per_dataset:
            rows['pooled'] = bootstrap(per_dataset, n_boot) + (
                sum(len(d) for d in per_dataset.values()),)

        def mean(values):
            values = [x for x in values if x is not None]
            return sum(values) / len(values) if values else None
        report[method] = dict(
            rows=rows, wins=out['wins'], losses=out['losses'], ties_right=out['ties_right'],
            ties_wrong=out['ties_wrong'], pairs=out['pairs'], missing=out['missing'],
            cost={side: dict(hours=mean([h for h, _ in out['cost'][side]]),
                             peak_mb=mean([p for _, p in out['cost'][side]]))
                  for side in ('variant', 'control')})
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('root', type=Path, help='runs/ tree (yours plus teammates\' runs copied in)')
    p.add_argument('--variant', type=parse_arm, required=True, help='operator:rank, e.g. hadamard:8')
    p.add_argument('--control', type=parse_arm, default=parse_arm('additive:8'))
    p.add_argument('--variant-lr', type=float, default=None)
    p.add_argument('--control-lr', type=float, default=None)
    p.add_argument('--methods', nargs='+', default=None)
    p.add_argument('--metric', choices=['final', 'immediate'], default='final')
    p.add_argument('--n-boot', type=int, default=2000)
    p.add_argument('--csv', type=Path, default=None)
    a = p.parse_args()
    report = compare(load_runs(a.root), a.variant, a.control, a.variant_lr, a.control_lr,
                     a.methods, a.metric, a.n_boot)
    if not report:
        raise SystemExit(f'no finished report-task runs of either arm under {a.root}')
    csv_rows = []
    print(f"{a.metric} accuracy, variant {a.variant} minus control {a.control} "
          f"(points; 95% bootstrap interval over items)")
    for method, r in sorted(report.items()):
        print(f'\n== {method}')
        for ds, (diff, lo, hi, n) in r['rows'].items():
            if diff is None:
                continue
            print(f'  {ds:9s} {100 * diff:+6.1f}  [{100 * lo:+6.1f}, {100 * hi:+6.1f}]  ({n} items)')
            csv_rows.append(dict(method=method, dataset=ds, metric=a.metric, diff=diff,
                                 lo=lo, hi=hi, n_items=n, wins=r['wins'], losses=r['losses'],
                                 ties_right=r['ties_right'], ties_wrong=r['ties_wrong'],
                                 variant_hours=r['cost']['variant']['hours'],
                                 control_hours=r['cost']['control']['hours'],
                                 variant_peak_mb=r['cost']['variant']['peak_mb'],
                                 control_peak_mb=r['cost']['control']['peak_mb']))
        print(f"  item-seed pairs: {r['wins']} wins, {r['losses']} losses, "
              f"{r['ties_right']} both right, {r['ties_wrong']} both wrong")
        rates = sorted({(lv, lc) for _, _, lv, lc in r['pairs']})
        print(f"  pairs (dataset, seed): {len(r['pairs'])}; rates variant/control: "
              + ', '.join(f'{lv:g}/{lc:g}' for lv, lc in rates))
        for side in ('variant', 'control'):
            c = r['cost'][side]
            hours = f"{c['hours']:.2f} h" if c['hours'] is not None else 'n/a'
            peak = f"{c['peak_mb']:.0f} MB" if c['peak_mb'] is not None else 'n/a'
            print(f'  {side:8s} mean wall {hours}, peak reserved {peak}')
        for info, side in r['missing']:
            print(f"  MISSING {side} run: {info['dataset']} seed {info['seed']}")
    if a.csv:
        a.csv.parent.mkdir(parents=True, exist_ok=True)
        with a.csv.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f'\nwrote {a.csv}')


if __name__ == '__main__':
    main()
