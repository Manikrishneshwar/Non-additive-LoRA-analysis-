#!/usr/bin/env python3
"""Collect the paper's reported metrics across our experiments as a CSV."""
import csv
import json
from pathlib import Path
import argparse

def summarize(root: Path):
    data=[]
    for manifest in sorted(root.rglob('manifest.json')):
        m=json.loads(manifest.read_text())
        res=manifest.parent/'results'/f'seed_{m["seed"]}'/'results.json'
        if not res.is_file():
            continue
        r=json.loads(res.read_text())
        data.append({
            **{k:m.get(k) for k in ('dataset','method','operator','rank','alpha',
                                      'placement','n_tasks','seed','lr',
                                      'group_size','top_k','items_per_task','task_offset','model')},
            'micro_batch':m.get('micro_batch',8),  # 8 = the paper's batch; less = accumulated
            'final_retention':r.get('avg_final_accuracy'),
            'immediate_acquisition':r.get('avg_immediate_accuracy'),
            'forgetting':r.get('avg_forgetting'),
            'forward_transfer':r.get('avg_forward_transfer'),
            'results_path':str(res),
        })
    return data

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('runs'))
    p.add_argument('--output',type=Path,default=Path('results/comparison.csv'))
    a=p.parse_args()
    rows=summarize(a.root)
    if not rows:
        raise SystemExit('No completed results found under '+str(a.root))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    print(f'Wrote {len(rows)} completed runs to {a.output}')
