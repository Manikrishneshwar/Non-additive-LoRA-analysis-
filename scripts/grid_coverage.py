#!/usr/bin/env python3
"""Which cells of the core grid have a finished result, and which are still missing.

    python scripts/grid_coverage.py ROOT [ROOT ...]        # e.g. ~/composecl_results/clsp ~/composecl_results/arch_a100

Core grid (tiny scale, Qwen3-1.7B-Base): 3 datasets x 2 methods (vanilla, si_sd_replay) x 7 arms
(add r = 1, 2, 4, 8; sparse g = 1, 2, 4 at stored rank 8) x 2 seeds = 84 cells, each at the learning
rate picked on the dev tasks for its method and arm family. A cell counts once, whichever root has
it; a cell present in several roots is listed under "duplicates" so you can check they agree.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

DATASETS = ('symbol_qa', 'llm_qa', 'real_qa')
METHODS = ('vanilla', 'si_sd_replay')
SEEDS = (41, 42)
ARMS = [('additive', r, None) for r in (1, 2, 4, 8)] + [('sparse', 8, g) for g in (1, 2, 4)]
# Learning rate picked on the dev tasks by scripts/pick_lr.py, per (method, arm family); 5e-4 is the
# paper's rate and wins ties. Dense controls r = 1, 2, 4 are one family (swept at r = 2); additive
# r = 8 (the base arm) has its own sweep.  Update this table if the dev runs change the picks.
PICKED_LR = {('vanilla', 'additive'): 1e-3, ('si_sd_replay', 'additive'): 1e-3,
             ('vanilla', 'additive8'): 5e-4, ('si_sd_replay', 'additive8'): 5e-4,   # tie -> default
             ('vanilla', 'sparse'): 5e-4, ('si_sd_replay', 'sparse'): 1e-3}


def family(op, rank):
    return 'additive8' if op == 'additive' and rank == 8 else op


def cell_key(ds, method, op, rank, group, seed):
    return ds, method, op, rank, group, seed


def load(roots):
    found = defaultdict(list)
    for root in roots:
        for man in Path(root).rglob('manifest.json'):
            m = json.loads(man.read_text())
            if m.get('items_per_task') != 6 or m.get('task_offset') or m.get('n_tasks') != 5:
                continue                                      # dev-sweep or other-scale runs
            res = man.parent / 'results' / f"seed_{m['seed']}" / 'results.json'
            if not res.is_file():
                continue
            group = m.get('group_size') if m['operator'] == 'sparse' else None
            lr = float(m.get('lr', 5e-4))
            found[(m['dataset'], m['method'], m['operator'], m['rank'], group, m['seed'], lr)].append(str(root))
    return found


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('roots', nargs='+')
    a = p.parse_args()
    found = load(a.roots)
    missing, dup, have = [], [], 0
    for ds in DATASETS:
        for method in METHODS:
            for op, rank, group in ARMS:
                for seed in SEEDS:
                    lr = PICKED_LR[(method, family(op, rank))]
                    roots = found.get((ds, method, op, rank, group, seed, lr), [])
                    if roots:
                        have += 1
                        if len(roots) > 1:
                            dup.append((ds, method, op, rank, group, seed))
                    else:
                        missing.append(f'{ds[:3]} {method:12s} {op[:3]}{rank if op == "additive" else "-g" + str(group)} seed {seed}')
    print(f'core grid: {have} of {len(DATASETS) * len(METHODS) * len(ARMS) * len(SEEDS)} cells done')
    print(f'cells present in more than one root: {len(dup)}')
    for line in missing:
        print('missing:', line)


if __name__ == '__main__':
    main()
