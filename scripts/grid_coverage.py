#!/usr/bin/env python3
"""Which cells of the core grid have a finished result, and which are still missing.

    python scripts/grid_coverage.py ROOT [ROOT ...]        # e.g. ~/composecl_results/<root-a> ~/composecl_results/<root-b>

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
             ('vanilla', 'sparse'): 5e-4, ('si_sd_replay', 'sparse'): 1e-3,
             # the load-balanced router is read at the rate of the plain sparse arm it is compared with
             ('vanilla', 'sparse_bal'): 5e-4, ('si_sd_replay', 'sparse_bal'): 1e-3,
             # merged allocation, additive r = 8 only (12 dev runs, Dec 4; pick_lr.py --methods merge
             # si_sd_replay_merge: vanilla merged 0.444 at 5e-4 vs 0.411 at 1e-3; anchored merged
             # 0.567 vs 0.589, a margin of 0.022 against the 0.02 tie width). Other merged arms
             # (moment, orthogonal, the additive r = 4 control) add their own pick; unlisted arms are
             # read at 5e-4 by scripts/results_table.py.
             ('merge', 'additive8'): 5e-4, ('si_sd_replay_merge', 'additive8'): 1e-3,
             # moment-gated, anchored merged (6 dev runs on a full A100, Dec 7; pick_lr.py --methods
             # si_sd_replay_merge: 0.522 at 1e-3 against 0.244 at 5e-4, far past the tie width). Its
             # vanilla merged runs (Joy Bhalla, slice) were read at 5e-4 and are not in the tables.
             ('si_sd_replay_merge', 'moment'): 1e-3,
             # Hadamard r = 8 (Ryan Binder), shared allocation: dev tasks 50 to 54, sweep extended
             # upward until the top rate stopped winning (docs/HADAMARD_PIPELINE.md section 8),
             # pick_lr.py --min-acq 0.10 --methods <method>: vanilla 0.478 at 5e-3 vs 0.433 at 1e-2;
             # si_sd_replay 0.489 at 1e-2, tied with 2e-2 (the lower rate kept). Merged, own dev sweep to 4e-2:
             # merge 0.456 at 2e-2 vs 0.356 at 1e-2 and 0.200 at 4e-2; si_sd_replay_merge 0.844 vs 0.667 and 0.133.
             ('vanilla', 'hadamard'): 5e-3, ('si_sd_replay', 'hadamard'): 1e-2,
             ('merge', 'hadamard'): 2e-2, ('si_sd_replay_merge', 'hadamard'): 2e-2}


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
            if m.get('route_balance'):
                continue                                      # a balanced router is not part of the core grid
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
