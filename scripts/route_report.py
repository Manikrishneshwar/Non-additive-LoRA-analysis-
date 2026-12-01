#!/usr/bin/env python3
"""Summarise sparse-routing utilisation from the route_stats.json written at each task save.

    python scripts/route_report.py runs/symbol_qa/si_sd_replay/sparse/r8_all_g2k1/seed_41
    python scripts/route_report.py <run_dir> --output results/route_seed41.csv

Per task: mean normalised entropy of group usage over modules (1.0 = perfectly
balanced, 0.0 = one group takes every selection), the lowest module entropy,
the mean largest group share (uniform = 1/n_groups), and the fraction of
modules where one group takes more than half of all selections. Counts include
padding tokens and the replay batches (training forwards of the student only).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def normalized_entropy(counts):
    total = float(sum(counts))
    if total <= 0 or len(counts) < 2:
        return 1.0
    shares = [c / total for c in counts if c > 0]
    return -sum(s * math.log(s) for s in shares) / math.log(len(counts))


def summarize(payload):
    entropies, max_shares, tokens = [], [], []
    for entry in payload['modules'].values():
        counts = entry['counts']
        total = float(sum(counts)) or 1.0
        entropies.append(normalized_entropy(counts))
        max_shares.append(max(counts) / total)
        tokens.append(entry['tokens'])
    n = len(entropies)
    return {
        'modules': n,
        'tokens_per_module': sum(tokens) / n,
        'mean_norm_entropy': sum(entropies) / n,
        'min_norm_entropy': min(entropies),
        'mean_max_share': sum(max_shares) / n,
        'frac_modules_max_share_gt_half': sum(s > 0.5 for s in max_shares) / n,
    }


def collect(run_dir):
    files = sorted(Path(run_dir).rglob('after_task_*/route_stats.json'),
                   key=lambda path: int(path.parent.name.rsplit('_', 1)[-1]))
    rows = []
    for path in files:
        row = {'task': int(path.parent.name.rsplit('_', 1)[-1])}
        row.update(summarize(json.loads(path.read_text())))
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run_dir', type=Path)
    p.add_argument('--output', type=Path, default=None)
    a = p.parse_args()
    rows = collect(a.run_dir)
    if not rows:
        raise SystemExit(f'no route_stats.json under {a.run_dir} (sparse runs only)')
    cols = list(rows[0])
    print('  '.join(f'{c:>20}' for c in cols))
    for row in rows:
        print('  '.join(f'{row[c]:>20.4g}' if isinstance(row[c], float) else f'{row[c]:>20}'
                        for c in cols))
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        with a.output.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=cols)
            writer.writeheader()
            writer.writerows(rows)
        print(f'wrote {a.output}')


if __name__ == '__main__':
    main()
