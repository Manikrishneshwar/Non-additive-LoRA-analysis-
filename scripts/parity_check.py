#!/usr/bin/env python3
"""Is a run on another GPU the same experiment as a run on the reference GPU?

    python scripts/parity_check.py REF/results.json NEW/results.json [--tolerate-answers FRACTION]

Exit 0 only if the accuracy matrix, the summary metrics and the per-item detail log (the
generated answers) are all identical. A run on different hardware can differ in the 4th digit
of the loss and, after ~10 steps per task, in the answers (a MIG slice vs a full A100 did), so
results from a new GPU type are used in tables only after this passes on one run.

Anchored (replay) runs are NOT bit-reproducible even on one cluster: the same cell run twice on
the same A100 type gave identical accuracy matrices but 4 of 150 generated answers differed.
For those, compare against the same-cluster rerun noise: pass --tolerate-answers 0.03 (or the
fraction a rerun showed) to accept differences in generated answers only. Every other metric
must still be identical.
"""
import json
import sys



def main(ref_path, new_path, tolerate=0.0):
    ref, new = (json.load(open(p)) for p in (ref_path, new_path))
    same = True
    n_diff, n_all = (count_answer_differences(ref['detail_log'], new['detail_log'])
                     if 'detail_log' in ref and 'detail_log' in new else (0, 0))
    for key in sorted(set(ref) | set(new)):
        if 'time' in key:                  # wall-clock differs between machines
            continue
        ok = ref.get(key) == new.get(key)
        if key == 'detail_log' and not ok and n_all and n_diff / n_all <= tolerate:
            print(f'within tolerance ({tolerate:.0%}) {key}')
            continue
        same &= ok
        print(f"{'same     ' if ok else 'DIFFERENT'} {key}")
    if 'accuracy_matrix' in ref and 'accuracy_matrix' in new:
        d = max((abs(a - b) for ra, rb in zip(ref['accuracy_matrix'], new['accuracy_matrix'])
                 for a, b in zip(ra, rb)), default=0.0)
        print(f'max |accuracy difference| = {d:.6f}')
    if n_all:
        print(f'generated answers that differ: {n_diff} of {n_all}')
    print('PARITY OK: identical results' if same else 'PARITY FAILED: results differ')
    return 0 if same else 1


def count_answer_differences(a, b):
    """(number of per-item generated answers that differ, number compared) over the detail log."""
    n_diff = n_all = 0
    for stage_a, stage_b in zip(a, b):
        for item_a, item_b in zip(stage_a.get('results', []), stage_b.get('results', [])):
            n_all += 1
            n_diff += item_a.get('generated') != item_b.get('generated')
    return n_diff, n_all


if __name__ == '__main__':
    args = sys.argv[1:]
    tol = 0.0
    if '--tolerate-answers' in args:
        i = args.index('--tolerate-answers')
        tol = float(args[i + 1])
        del args[i:i + 2]
    if len(args) != 2:
        raise SystemExit(__doc__)
    sys.exit(main(*args, tolerate=tol))
