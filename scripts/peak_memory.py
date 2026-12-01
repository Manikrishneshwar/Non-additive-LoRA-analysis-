#!/usr/bin/env python3
"""Peak GPU memory of finished runs, read from upstream's mem_log.jsonl.

    python scripts/peak_memory.py runs --limit-mb 20000 --newest 2

Upstream's train.py and evaluate.py already append max_alloc_mb / max_reserved_mb
rows to mem_log.jsonl in their output directories; this only summarises them.
A Skipjack MIG slice (2g.20gb) offers about 20 GB; reserved memory (what the
allocator holds) is the number that must fit, allocated is the lower bound.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def peak_of(path):
    """(peak allocated MB, peak reserved MB) over every row of one log."""
    alloc = reserved = 0
    for line in Path(path).read_text().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        alloc = max(alloc, row.get('max_alloc_mb') or 0)
        reserved = max(reserved, row.get('max_reserved_mb') or 0)
    return alloc, reserved


def scan(root):
    logs = sorted(Path(root).rglob('mem_log.jsonl'), key=lambda p: p.stat().st_mtime,
                  reverse=True)
    return [{'log': str(p), 'peak_alloc_mb': a, 'peak_reserved_mb': r}
            for p in logs for a, r in [peak_of(p)]]


def over_limit(rows, limit_mb):
    return [row for row in rows if row['peak_reserved_mb'] > limit_mb]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('root', type=Path)
    p.add_argument('--limit-mb', type=float, default=20000,
                   help='GPU memory available to one job (default: 20000, a 2g.20gb slice)')
    p.add_argument('--newest', type=int, default=None, help='only the N most recent logs')
    a = p.parse_args()
    rows = scan(a.root)[:a.newest]
    if not rows:
        raise SystemExit(f'no mem_log.jsonl under {a.root}')
    for row in rows:
        share = 100 * row['peak_reserved_mb'] / a.limit_mb
        flag = '  OVER THE LIMIT' if row['peak_reserved_mb'] > a.limit_mb else ''
        print(f"{row['peak_alloc_mb']:8.0f} MB alloc  {row['peak_reserved_mb']:8.0f} MB reserved "
              f"({share:4.0f}% of {a.limit_mb:g})  {row['log']}{flag}")


if __name__ == '__main__':
    main()
