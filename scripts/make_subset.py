#!/usr/bin/env python3
"""Build a small, stratified, deterministic subset of a ComposeCL task stream.

    python scripts/make_subset.py --dataset real_qa --n-tasks 5 --items-per-task 6

keeps the first N tasks (the same tasks ``--n_tasks N`` uses) and K items of
each, written to a derived data directory that upstream's unmodified
train.py / evaluate.py can read with --data_dir. Upstream reads only
manifest.json (n_tasks), train_texts.json and test_items.json; we also write
train_items.json. Training and test items are the same associations
(test_equals_train), so both files get the same items.

Stratification: strata are the item's ``category`` (Symbol-QA and LLM-QA: one
per task, so this is a seeded random K per task) or ``dataset`` (Real-QA: ~10
source datasets mixed inside every task). Each pick comes from the stratum
with the fewest picks so far across the whole stream, then a random item in
it, so source mix stays balanced across tasks as well as within them. Output
is deterministic in (source, n_tasks, K, seed): every method and training seed
sees exactly the same items.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUBSET_ROOT = ROOT / 'data_subsets'
STRATUM_KEYS = ('category', 'dataset')


def subset_dir(dataset, n_tasks, items_per_task, seed=0, root=SUBSET_ROOT, task_offset=0):
    suffix = f'_o{task_offset}' if task_offset else ''
    return Path(root) / f'{dataset}_T{n_tasks}_n{items_per_task}_s{seed}{suffix}'


def stratum_of(item):
    for key in STRATUM_KEYS:
        if key in item:
            return item[key]
    return 'all'


def pick_balanced(items, k, rng, taken):
    """Indices of k items: always from the stratum with the fewest picks so far.

    ``taken`` is a Counter shared across tasks (mutated), so strata stay
    balanced over the whole stream. Ties go to the stratum picked least within
    this task (a task's items spread over sources), then to ``rng``, which also
    chooses the item inside a stratum.
    """
    pools = defaultdict(list)
    for index, item in enumerate(items):
        pools[stratum_of(item)].append(index)
    for stratum in sorted(pools):
        rng.shuffle(pools[stratum])
    if k > len(items):
        raise ValueError(f'asked for {k} items but the task has only {len(items)}')
    chosen, here = [], Counter()
    for _ in range(k):
        live = sorted(s for s, pool in pools.items() if pool)
        fewest = min((taken[s], here[s]) for s in live)
        stratum = rng.choice([s for s in live if (taken[s], here[s]) == fewest])
        chosen.append(pools[stratum].pop())
        taken[stratum] += 1
        here[stratum] += 1
    return sorted(chosen)


def _load(path):
    with open(path) as handle:
        return json.load(handle)


def _dump(obj, path):
    with open(path, 'w') as handle:
        json.dump(obj, handle)


def build_subset(src, out, n_tasks, items_per_task, seed=0, task_offset=0):
    """Write the subset to ``out`` (idempotent, safe if several jobs race).

    ``task_offset`` skips that many tasks first, so learning-rate tuning can use tasks we never
    report on (for example 50 to 54). The derived directory renumbers them 0..n_tasks-1.
    """
    src, out = Path(src), Path(out)
    params = {'n_tasks': n_tasks, 'items_per_task': items_per_task, 'seed': seed,
              'task_offset': task_offset}
    done = out / 'subset_info.json'
    if done.is_file():
        info = _load(done)
        if {k: info.get(k, 0 if k == 'task_offset' else None) for k in params} != params:
            raise RuntimeError(f'{out} exists with different parameters: {info}')
        return out
    manifest = _load(src / 'manifest.json')
    room = manifest['n_tasks'] - task_offset
    if task_offset < 0 or not 1 <= n_tasks <= room:
        raise ValueError(f'need 1 <= n_tasks <= {room} after skipping {task_offset} tasks')
    rng = random.Random(seed)
    taken = Counter()
    tmp = out.with_name(out.name + f'.tmp{os.getpid()}')
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    selected, composition = {}, {}
    for t in range(n_tasks):
        task_src = src / f'task_{t + task_offset}'
        train_items = _load(task_src / 'train_items.json')
        texts = _load(task_src / 'train_texts.json')
        idx = pick_balanced(train_items, items_per_task, rng, taken)
        sub_items = [train_items[i] for i in idx]
        ids = {item['id'] for item in sub_items}
        test_items = [item for item in _load(task_src / 'test_items.json')
                      if item['id'] in ids]
        if len(test_items) != len(sub_items):
            raise RuntimeError(f'task {t}: test items do not cover the chosen train items')
        if 'train_text' in sub_items[0]:  # texts are a shuffled copy: filter, keep order
            wanted = {item['train_text'] for item in sub_items}
            sub_texts = [x for x in texts if x in wanted]
        else:  # Real-QA: texts are index-aligned with items
            for i in idx:
                if not texts[i].startswith('Question: ' + train_items[i]['query']):
                    raise RuntimeError(f'task {t}: train_texts[{i}] not aligned with items')
            sub_texts = [texts[i] for i in idx]
        if len(sub_texts) != len(sub_items):
            raise RuntimeError(f'task {t}: {len(sub_texts)} texts for {len(sub_items)} items')
        task_out = tmp / f'task_{t}'
        task_out.mkdir()
        _dump(sub_items, task_out / 'train_items.json')
        _dump(test_items, task_out / 'test_items.json')
        _dump(sub_texts, task_out / 'train_texts.json')
        selected[t] = [item['id'] for item in sub_items]
        composition[t] = dict(Counter(stratum_of(item) for item in sub_items))

    sub_manifest = dict(manifest)
    sub_manifest['n_tasks'] = n_tasks
    for key in ('items_per_task', 'uniform_n'):
        if key in sub_manifest:
            sub_manifest[key] = items_per_task
    for key in ('tasks', 'tasks_in_order'):
        if isinstance(sub_manifest.get(key), list):
            entries = [dict(entry) for entry in sub_manifest[key][task_offset:task_offset + n_tasks]]
            for t, entry in enumerate(entries):
                for count in ('n_train', 'n_test', 'n_eval', 'n_train_texts'):
                    if count in entry:
                        entry[count] = items_per_task
                if 'dataset_composition' in entry:
                    entry['dataset_composition'] = composition[t]
            sub_manifest[key] = entries
    sub_manifest['subset'] = dict(params, source=str(src))
    _dump(sub_manifest, tmp / 'manifest.json')
    _dump(dict(params, source=str(src), strata_counts=dict(taken), composition_per_task=composition,
               selected_ids=selected), tmp / 'subset_info.json')
    try:
        os.rename(tmp, out)
    except OSError:  # another job finished first; its copy is identical (deterministic)
        shutil.rmtree(tmp, ignore_errors=True)
        if not done.is_file():
            raise
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', required=True)
    p.add_argument('--n-tasks', type=int, required=True)
    p.add_argument('--items-per-task', type=int, required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--task-offset', type=int, default=0,
                   help='skip this many tasks first (dev tasks for learning-rate tuning)')
    p.add_argument('--upstream', type=Path, default=ROOT / 'third_party' / 'compose-cl')
    p.add_argument('--out-root', type=Path, default=SUBSET_ROOT)
    a = p.parse_args()
    sys.path.insert(0, str(ROOT))
    from scripts.run_experiment import DATASET_PATHS
    out = build_subset(a.upstream / DATASET_PATHS[a.dataset],
                       subset_dir(a.dataset, a.n_tasks, a.items_per_task, a.seed, a.out_root,
                                  a.task_offset),
                       a.n_tasks, a.items_per_task, a.seed, a.task_offset)
    info = _load(out / 'subset_info.json')
    print(f'subset: {out}')
    print('items per stratum:', info['strata_counts'])


if __name__ == '__main__':
    main()
