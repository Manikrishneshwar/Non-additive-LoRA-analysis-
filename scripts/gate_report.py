#!/usr/bin/env python3
"""Summarise moment-gate behaviour from the gate_stats.jsonl a moment-gated run writes.

    python scripts/gate_report.py runs/symbol_qa/merge/moment/r8_all_qwen3-1.7b-base_T5_n6/seed_41
    python scripts/gate_report.py <run_dir> --output results/gates_seed41.csv

The bridge appends one line per merge, i.e. per task: for every LoRA module, the
gates baked into that task's merged weights, the EMA mean and spread of each
component's strength, and how many times the tracker updated. Per task this prints:

- updates: mean tracker updates per module. It should equal the task's optimizer
  steps (one update per step, however many forwards a step runs); if it does not,
  the once-per-step guard is not working on this hardware/optimizer.
- mean_gate / min_gate / max_gate: over every component of every module.
- mean_gate_spread: mean over modules of the standard deviation of the gates across
  that module's components (H2's "gate variance": 0 means the gate only rescales the
  update; larger means it favours some components over others).
- frac_at_floor: share of gates at the lower clamp (spec gates only; blank when the
  gates are normalized, since the clamp then no longer marks a fixed value).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


def _std(values):
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))


def summarize(record):
    modules = record['modules']
    gates = [g for entry in modules.values() for g in entry['gates']]
    spreads = [_std(entry['gates']) for entry in modules.values()]
    counts = [entry['count'] for entry in modules.values()]
    n = len(modules)
    row = {
        'modules': n,
        'updates': sum(counts) / n,
        'mean_gate': sum(gates) / len(gates),
        'min_gate': min(gates),
        'max_gate': max(gates),
        'mean_gate_spread': sum(spreads) / n,
        'frac_at_floor': None,
    }
    if not record.get('normalize', False):
        floor = record.get('floor', 0.05)
        row['frac_at_floor'] = sum(g <= floor + 1e-6 for g in gates) / len(gates)
    return row


def collect(run_dir):
    rows = []
    for path in sorted(Path(run_dir).rglob('gate_stats.jsonl')):
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            row = {'task': record['merge_index']}
            row.update(summarize(record))
            rows.append(row)
    return sorted(rows, key=lambda row: row['task'])


def _cell(value):
    if value is None:
        return f'{"":>17}'
    return f'{value:>17.4g}' if isinstance(value, float) else f'{value:>17}'


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('run_dir', type=Path)
    p.add_argument('--output', type=Path, default=None)
    a = p.parse_args()
    rows = collect(a.run_dir)
    if not rows:
        raise SystemExit(f'no gate_stats.jsonl under {a.run_dir} (moment-gated runs only)')
    cols = list(rows[0])
    print('  '.join(f'{c:>17}' for c in cols))
    for row in rows:
        print('  '.join(_cell(row[c]) for c in cols))
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        with a.output.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=cols)
            writer.writeheader()
            writer.writerows(rows)
        print(f'wrote {a.output}')


if __name__ == '__main__':
    main()
