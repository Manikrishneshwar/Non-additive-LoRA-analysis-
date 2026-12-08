#!/usr/bin/env python3
"""Routing audit of every sparse run: how evenly the router spreads tokens over its groups, and
whether different tasks use different groups.

    python scripts/route_audit.py RESULT_TREE [RESULT_TREE ...] \
        --out docs/route_audit

Reads each report-scale sparse run's `route_stats.json` (one per task, counts reset after each save,
so a file is that task's usage; padding tokens and, under anchored training, the replay batches are
counted) and its final retention. Dev-task runs (a task offset) are left out, as in results_table.py.
The first root that holds a cell wins a duplicate. Parity runs that activate every group are left out
(nothing is routed in them).

Per module and task, with G = 8 / g groups and f_j the share of tokens that selected group j:
  entropy      normalized to [0, 1]; 1 = every group used equally
  effective groups   exp(entropy of the selection shares), in [1, G]
  stored rank used   g * effective groups: how much of the stored rank 8 the router really uses
  dead group   f_j < 1%;  always-on group   f_j > 90% (a group that is dense for nearly every token)
Across tasks, per module: cosine similarity of the group-usage vectors of consecutive tasks, and
whether the most-used group is the same. High similarity means the tasks share groups; low means
the routing separates them.

Balance and active rank are confounded across arms (a bigger g has fewer groups), so this audit says
how the router behaves, not whether balance would raise retention; that needs a balanced router run.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

SCALE_ITEMS = {'tiny': 6, 'mid': None}
MODULE_RE = re.compile(r'layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)')
DEAD_BELOW, ALWAYS_ABOVE = 0.01, 0.90
TYPES = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')
DEPTHS = ('early', 'middle', 'late')


def mean(xs):
    """Mean of the values that exist (None for none), so a module type a run lacks reads as '-'."""
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def module_stats(counts, tokens):
    """Balance of one module's group usage in one task."""
    n = len(counts)
    total = float(sum(counts))
    shares = [c / total for c in counts] if total > 0 else [1.0 / n] * n
    entropy = -sum(s * math.log(s) for s in shares if s > 0)
    freq = [c / tokens for c in counts] if tokens else [0.0] * n
    return {'shares': shares, 'h_norm': entropy / math.log(n) if n > 1 else 1.0,
            'eff_groups': math.exp(entropy), 'max_freq': max(freq),
            'dead': sum(f < DEAD_BELOW for f in freq), 'always': sum(f > ALWAYS_ABOVE for f in freq)}


def depth_band(layer, n_layers):
    return DEPTHS[min(2, 3 * layer // n_layers)]


def task_summary(payload):
    """Mean balance over modules for one task's route_stats.json, plus the per-module detail."""
    g, k = payload['group_size'], payload['top_k']
    mods = {}
    for name, entry in payload['modules'].items():
        m = MODULE_RE.search(name)
        if m:
            mods[name] = (int(m.group(1)), m.group(2), module_stats(entry['counts'], entry['tokens']))
    n_layers = 1 + max(layer for layer, _, _ in mods.values())
    n_groups = len(next(iter(payload['modules'].values()))['counts'])
    stats = [s for _, _, s in mods.values()]
    row = {'groups': n_groups, 'uniform_freq': k / n_groups,
           'h_norm': mean(s['h_norm'] for s in stats), 'eff_groups': mean(s['eff_groups'] for s in stats),
           'max_freq': mean(s['max_freq'] for s in stats),
           'frac_dead': mean(s['dead'] > 0 for s in stats), 'frac_always': mean(s['always'] > 0 for s in stats)}
    row['stored_rank_used'] = g * row['eff_groups']
    for t in TYPES:
        row[t] = mean(s['h_norm'] for _, ty, s in mods.values() if ty == t)
    for band in DEPTHS:
        row[band] = mean(s['h_norm'] for layer, _, s in mods.values() if depth_band(layer, n_layers) == band)
    return row, {name: s['shares'] for name, (_, _, s) in mods.items()}


def cosine(a, b):
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0


def overlap(shares_a, shares_b):
    """Mean over modules of the cosine similarity of two tasks' usage, and how often the top group agrees."""
    names = [n for n in shares_a if n in shares_b]
    return (mean(cosine(shares_a[n], shares_b[n]) for n in names),
            mean(max(range(len(shares_a[n])), key=shares_a[n].__getitem__)
                 == max(range(len(shares_b[n])), key=shares_b[n].__getitem__) for n in names))


def load_runs(roots):
    """[run] for every report-scale sparse run that has route statistics; first root wins a cell."""
    out, seen = [], set()
    for root in roots:
        for man in sorted(Path(root).rglob('manifest.json')):
            m = json.loads(man.read_text())
            if m.get('operator') != 'sparse' or m.get('task_offset') or m.get('n_tasks') != 5:
                continue
            if m['group_size'] * m['top_k'] >= m['rank']:       # every group active: a parity check, no routing
                continue
            scale = next((s for s, n in SCALE_ITEMS.items() if (m.get('items_per_task') or None) == n), None)
            files = sorted((man.parent / 'checkpoints').rglob('after_task_*/route_stats.json'),
                           key=lambda p: int(p.parent.name.rsplit('_', 1)[-1]))
            res = man.parent / 'results' / f"seed_{m['seed']}" / 'results.json'
            balance = float(m.get('route_balance') or 0.0)          # the balanced router is its own arm
            key = (scale, m['dataset'], m['method'], m.get('group_size'), m.get('top_k'), m['seed'],
                   float(m.get('lr', 5e-4)), balance)
            if scale is None or not files or not res.is_file() or key in seen:
                continue
            seen.add(key)
            tasks, shares = [], []
            for f in files:
                row, sh = task_summary(json.loads(f.read_text()))
                row['task'] = int(f.parent.name.rsplit('_', 1)[-1])
                tasks.append(row)
                shares.append(sh)
            pairs = [overlap(shares[i], shares[i + 1]) for i in range(len(shares) - 1)]
            first_last = overlap(shares[0], shares[-1]) if len(shares) > 1 else (None, None)
            out.append({'scale': scale, 'dataset': m['dataset'], 'method': m['method'], 'g': m['group_size'],
                        'k': m['top_k'], 'seed': m['seed'], 'lr': float(m.get('lr', 5e-4)),
                        'balance': balance, 'tasks': tasks,
                        'final': json.loads(res.read_text())['avg_final_accuracy'],
                        'cos_next': mean(p[0] for p in pairs), 'top_agree_next': mean(p[1] for p in pairs),
                        'cos_first_last': first_last[0]})
    return out


def arm_key(r):
    return (r['scale'], r['method'], r['g'], r['k'], r['lr'], r['balance'])


def lr_label(lr):
    """5e-4, 1e-3, 2.5e-4 (a plain '.0e' would print the last as 2e-4)."""
    mantissa, exponent = f'{lr:e}'.split('e')
    return f"{mantissa.rstrip('0').rstrip('.')}e{int(exponent)}"


def arm_label(key):
    scale, method, g, k, lr, balance = key
    router = f', balanced {balance:g}' if balance else ''
    return f'{scale}, {method}, g={g} top-{k}{router}, lr {lr_label(lr)}'


def f1(x, pct=False, nd=2):
    return '-' if x is None else (f'{100 * x:.0f}%' if pct else f'{x:.{nd}f}')


def summarize(runs):
    """{arm: dict of means over its runs and tasks}, in a stable order."""
    arms = defaultdict(list)
    for r in runs:
        arms[arm_key(r)].append(r)
    order = sorted(arms, key=lambda k: (k[0] != 'mid', k[1] != 'vanilla', k[1], k[2], k[3], k[5], k[4]))
    out = {}
    for key in order:
        rs = arms[key]
        tasks = [t for r in rs for t in r['tasks']]
        cols = ('h_norm', 'eff_groups', 'stored_rank_used', 'max_freq', 'uniform_freq', 'frac_dead',
                'frac_always') + TYPES + DEPTHS
        row = {c: mean(t[c] for t in tasks) for c in cols}
        row.update(n=len(rs), final=mean(r['final'] for r in rs), groups=tasks[0]['groups'],
                   cos_next=mean(r['cos_next'] for r in rs), top_agree=mean(r['top_agree_next'] for r in rs),
                   cos_first_last=mean(r['cos_first_last'] for r in rs),
                   by_task=[mean(t['h_norm'] for r in rs for t in r['tasks'] if t['task'] == i)
                            for i in range(5)])
        out[key] = row
    return out


def md_table(head, rows):
    return '\n'.join(['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
                     + ['| ' + ' | '.join(r) + ' |' for r in rows])


def report(runs):
    s = summarize(runs)
    balance = [[arm_label(k), str(v['n']), f1(100 * v['final'], nd=1), str(v['groups']),
                f1(v['h_norm']), f1(v['eff_groups'], nd=1), f1(v['stored_rank_used'], nd=1),
                f'{f1(v["max_freq"])} / {f1(v["uniform_freq"])}', f1(v['frac_dead'], True),
                f1(v['frac_always'], True)] for k, v in s.items()]
    cross = [[arm_label(k), f1(v['cos_next']), f1(v['top_agree'], True), f1(v['cos_first_last'])]
             for k, v in s.items()]
    types = [[arm_label(k)] + [f1(v[t]) for t in TYPES] for k, v in s.items()]
    depth = [[arm_label(k)] + [f1(v[b]) for b in DEPTHS] for k, v in s.items()]
    traj = [[arm_label(k)] + [f1(x) for x in v['by_task']] for k, v in s.items()]
    return '\n\n'.join([
        '## A. Balance of group usage (means over modules, tasks and runs)',
        md_table(['Arm', 'Runs', 'Final retention %', 'Groups', 'Entropy (1 = even)', 'Effective groups',
                  'Stored rank used (of 8)', 'Most-used group, token share / even share',
                  'Modules with a dead group', 'Modules with an always-on group'], balance),
        '## B. Do tasks use different groups?',
        'Cosine similarity of group-usage vectors between consecutive tasks (1 = same usage), how often '
        'the most-used group is the same in consecutive tasks, and the same cosine between task 0 and task 4.',
        md_table(['Arm', 'Cosine, consecutive', 'Same top group', 'Cosine, first vs last'], cross),
        '## C. Entropy by module type', md_table(['Arm'] + [t.replace('_proj', '') for t in TYPES], types),
        '## D. Entropy by depth (layer thirds)', md_table(['Arm'] + list(DEPTHS), depth),
        '## E. Entropy by task (does balance drift?)',
        md_table(['Arm'] + [f'task {i}' for i in range(5)], traj)])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('roots', nargs='+')
    p.add_argument('--out', default='docs/route_audit', help='writes OUT.md and OUT_runs.csv')
    a = p.parse_args()
    runs = load_runs(a.roots)
    if not runs:
        raise SystemExit('no sparse runs with route_stats.json found')
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_files = sum(len(r['tasks']) for r in runs)
    head = (f'# Routing audit of the sparse runs\n\n{len(runs)} runs, {n_files} task checkpoints '
            f'(`python scripts/route_audit.py RESULT_TREE [RESULT_TREE ...]`). Counts include padding tokens and, '
            f'under anchored training, replay batches. See the script header for the definitions.\n\n')
    out.with_suffix('.md').write_text(head + report(runs) + '\n')
    cols = ['scale', 'dataset', 'method', 'g', 'k', 'balance', 'seed', 'lr', 'task', 'final', 'groups', 'h_norm',
            'eff_groups', 'stored_rank_used', 'max_freq', 'frac_dead', 'frac_always']
    with open(f'{out}_runs.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in runs:
            for t in r['tasks']:
                row = {**r, **t}
                w.writerow([f'{row[c]:.4f}' if isinstance(row[c], float) else row[c] for c in cols])
    print(f'{len(runs)} runs, {n_files} checkpoints -> {out.with_suffix(".md")}, {out}_runs.csv')


if __name__ == '__main__':
    main()
