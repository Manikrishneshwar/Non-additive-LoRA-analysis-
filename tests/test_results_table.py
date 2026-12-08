"""scripts/results_table.py: runs load with the right key, paired differences are pooled per
question, and an arm with no runs shows placeholders instead of numbers."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('results_table', ROOT / 'scripts' / 'results_table.py')
rt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rt)


def write_run(root, dataset, method, operator, rank, seed, correct, lr=5e-4, group=2, top_k=1,
              offset=0, name='run', items_per_task=6):
    """One run (tiny scale unless items_per_task=None): `correct` is the list of booleans scored at the
    last checkpoint."""
    d = root / name / f'seed_{seed}'
    (d / 'results' / f'seed_{seed}').mkdir(parents=True)
    (d / 'manifest.json').write_text(json.dumps(dict(
        dataset=dataset, method=method, operator=operator, rank=rank, seed=seed, lr=lr,
        group_size=group, top_k=top_k, items_per_task=items_per_task, task_offset=offset, n_tasks=5)))
    results = [{'id': f'task_{i // 6}_item_{i}', 'correct': c} for i, c in enumerate(correct)]
    final = sum(correct) / len(correct)
    (d / 'results' / f'seed_{seed}' / 'results.json').write_text(json.dumps({
        'avg_final_accuracy': final, 'avg_forgetting': 0.1, 'avg_immediate_accuracy': 0.9,
        'detail_log': [{'after_task': 3, 'results': results[:6]}, {'after_task': 4, 'results': results}]}))


def fill(root, operator, rank, correct_by_cell, method='vanilla', **kw):
    for i, ds in enumerate(rt.DATASETS):
        for j, seed in enumerate(rt.SEEDS):
            write_run(root, ds, method, operator, rank, seed, correct_by_cell[2 * i + j],
                      name=f'{ds}-{method}-{operator}-{rank}-{seed}-{kw.get("group")}-{kw.get("top_k")}-{kw.get("lr")}', **kw)


def test_dev_runs_and_other_top_k_are_not_report_runs(tmp_path):
    ok = [True] * 30
    write_run(tmp_path, 'llm_qa', 'vanilla', 'additive', 8, 41, ok, name='a')
    write_run(tmp_path, 'llm_qa', 'vanilla', 'additive', 8, 42, ok, offset=50, name='dev')
    write_run(tmp_path, 'llm_qa', 'vanilla', 'sparse', 8, 41, ok, group=2, top_k=1, name='g2k1')
    write_run(tmp_path, 'llm_qa', 'vanilla', 'sparse', 8, 41, [False] * 30, group=2, top_k=4, name='g2k4')
    runs = rt.load_runs([tmp_path])
    assert len(runs) == 3                                       # the dev run is left out
    assert runs[('llm_qa', 'vanilla', 'sparse', 8, 2, 1, 41, 5e-4)]['final'] == 1.0
    assert runs[('llm_qa', 'vanilla', 'sparse', 8, 2, 4, 41, 5e-4)]['final'] == 0.0


def test_first_root_wins_a_cell_present_in_both(tmp_path):
    a, b = tmp_path / 'a', tmp_path / 'b'
    write_run(a, 'llm_qa', 'vanilla', 'additive', 8, 41, [True] * 30, name='x')
    write_run(b, 'llm_qa', 'vanilla', 'additive', 8, 41, [False] * 30, name='x')
    assert next(iter(rt.load_runs([a, b]).values()))['final'] == 1.0


def test_paired_difference_counts_and_pools_the_two_seeds_of_a_question():
    base = [{'items': {f'q{i}': i < 10 for i in range(30)}} for _ in range(6)]
    arm = [{'items': {f'q{i}': i < 15 for i in range(30)}} for _ in range(6)]   # 5 more right
    d = rt.paired_difference(arm, base, boot=2000)
    assert (d['wins'], d['ties'], d['losses']) == (30, 150, 0)          # 5 questions x 6 cells
    assert d['n'] == 180 and d['mean'] == pytest.approx(30 / 180)
    assert d['lo'] > 0                                                  # every difference is a win


def test_identical_arms_have_zero_difference_and_a_zero_interval():
    cells = [{'items': {f'q{i}': i % 2 == 0 for i in range(30)}} for _ in range(6)]
    d = rt.paired_difference(cells, cells, boot=500)
    assert d['mean'] == 0 and d['lo'] == 0 and d['hi'] == 0 and d['losses'] == 0


def test_a_missing_cell_is_skipped_not_counted():
    arm = [{'items': {'q0': True}}] + [None] * 5
    base = [{'items': {'q0': False}}] * 6
    assert rt.paired_difference(arm, base, boot=200)['n'] == 1
    assert rt.paired_difference([None] * 6, base) is None


def test_table_fills_base_and_sparse_and_leaves_other_operators_blank(tmp_path):
    cell = lambda n: [i < n for i in range(30)]                          # noqa: E731
    fill(tmp_path, 'additive', 8, [cell(10)] * 6)
    fill(tmp_path, 'sparse', 8, [cell(15)] * 6, group=2, top_k=1)
    runs = rt.load_runs([tmp_path])
    head, rows = rt.retention_table(runs, rt.SHARED_METHODS, [('Base', [rt.BASE]), ('Sparse', rt.SPARSE),
                                                              ('Others', [rt.HADAMARD])])
    by_label = {r[0]: r for kind, r in rows if kind == 'row' and not r[0].startswith('Sparse g = 1')}
    base, g2, hadamard = by_label['Additive r = 8 (base)'], by_label['Sparse g = 2, top-1'], \
        by_label['Multiplicative / Hadamard (Ryan Binder)']
    assert base[3] == '33.3' and base[4] == 'reference'
    assert g2[3] == '50.0' and g2[4].startswith('+16.7') and g2[4].endswith('*')
    assert hadamard[3:6] == ['-', '-', '-']
    assert '8.72M' in base[2]


def test_partial_arm_is_labelled_with_how_many_runs_it_has(tmp_path):
    write_run(tmp_path, 'llm_qa', 'vanilla', 'additive', 8, 41, [True] * 30)
    runs = rt.load_runs([tmp_path])
    note = rt.partial(runs, rt.BASE, rt.SHARED_METHODS)
    assert 'vanilla n=1/6' in note and 'anchored' not in note


def test_empty_operator_gets_one_placeholder_row(tmp_path):
    fill(tmp_path, 'additive', 8, [[True] * 30] * 6, method='merge', lr=5e-4)
    runs = rt.load_runs([tmp_path])
    _, rows = rt.retention_table(runs, rt.MERGED_METHODS, [('Others', [rt.ORTHOGONAL])], show_lr=True)
    assert [r[0] for kind, r in rows if kind == 'row'] == [rt.ORTHOGONAL[0]]


def test_merged_base_is_read_at_the_rate_picked_on_dev_tasks():
    assert rt.lr_for('merge', 'additive', 8) == 5e-4
    assert rt.lr_for('si_sd_replay_merge', 'additive', 8) == 1e-3
    assert rt.lr_for('merge', 'orthogonal', 8) == rt.DEFAULT_LR    # no pick yet: the paper's rate
    assert rt.lr_for('si_sd_replay_merge', 'moment', 8) == 1e-3    # picked on 6 anchored-merged dev runs


def test_sensitivity_row_reads_the_other_rate_and_compares_with_the_picked_base(tmp_path):
    good, bad = [i < 20 for i in range(30)], [i < 5 for i in range(30)]
    fill(tmp_path, 'additive', 8, [good] * 6, method='si_sd_replay_merge', lr=1e-3)   # the picked rate
    fill(tmp_path, 'additive', 8, [bad] * 6, method='si_sd_replay_merge', lr=5e-4)
    runs = rt.load_runs([tmp_path])
    methods = [('si_sd_replay_merge', 'Anchored, merged')]
    _, rows = rt.retention_table(runs, methods, [('Base', [rt.BASE]), ('Sens', [(rt.BASE, rt.OTHER_LR)])],
                                 show_lr=True)
    base, other = [r for kind, r in rows if kind == 'row']
    assert base[3] == '1e-3' and base[4] == '66.7' and base[5] == 'reference'
    assert other[3] == '5e-4' and other[4] == '16.7' and other[5].startswith('-50.0') and other[5].endswith('*')


def test_each_sparse_arm_is_compared_with_dense_of_the_same_active_rank(tmp_path):
    cell = lambda n: [i < n for i in range(30)]                          # noqa: E731
    for g, n_sparse, n_dense in ((1, 18, 9), (2, 12, 12), (4, 9, 15)):
        fill(tmp_path, 'sparse', 8, [cell(n_sparse)] * 6, group=g, top_k=1)
        fill(tmp_path, 'additive', g, [cell(n_dense)] * 6, lr=1e-3)    # dense controls' picked rate
    runs = rt.load_runs([tmp_path])
    head, rows = rt.same_rank_table(runs, rt.SHARED_METHODS[:1])
    by_g = {r[0]: r for kind, r in rows}
    g1, g2, g4 = by_g['Sparse g = 1, top-1'], by_g['Sparse g = 2, top-1'], by_g['Sparse g = 4, top-1']
    assert (g1[1], g2[1], g4[1]) == ('Additive r = 1', 'Additive r = 2', 'Additive r = 4')
    assert g1[2:4] == ['60.0', '30.0'] and g1[4].startswith('+30.0') and g1[4].endswith('*')
    assert g2[4].startswith('+0.0') and not g2[4].endswith('*') and g2[5] == '0/180/0'
    assert g4[4].startswith('-20.0')                                    # sparse worse: the sign is kept
    assert 'LR 5e-4' in head[2] and 'LR 1e-3' in head[3]                # each arm at its own picked rate


def test_report_order_puts_the_same_rank_table_right_after_table_1():
    titles = [t for t, _ in rt.build({})]
    assert titles[:2] == ['Table 1. Final retention, shared LoRA: base vs sparse decomposition',
                          'Table 1b. Sparse decomposition vs dense additive at the same active rank']


def test_mid_scale_loads_only_full_item_runs_and_tiny_only_six_item_runs(tmp_path):
    write_run(tmp_path, 'llm_qa', 'vanilla', 'additive', 8, 41, [True] * 30, name='tiny')
    mid = tmp_path / 'mid' / 'seed_41'
    (mid / 'results' / 'seed_41').mkdir(parents=True)
    (mid / 'manifest.json').write_text(json.dumps(dict(
        dataset='llm_qa', method='vanilla', operator='additive', rank=8, seed=41, lr=5e-4,
        group_size=2, top_k=1, items_per_task=None, task_offset=0, n_tasks=5)))
    (mid / 'results' / 'seed_41' / 'results.json').write_text(json.dumps({
        'avg_final_accuracy': 0.5, 'avg_forgetting': 0.1, 'avg_immediate_accuracy': 0.9,
        'detail_log': [{'after_task': 4, 'results': [{'id': 'q0', 'correct': True}]}]}))
    assert [k[0] for k in rt.load_runs([tmp_path], 'tiny')] == ['llm_qa'] and len(rt.load_runs([tmp_path], 'tiny')) == 1
    assert len(rt.load_runs([tmp_path], 'mid')) == 1
    assert next(iter(rt.load_runs([tmp_path], 'mid').values()))['final'] == 0.5


def test_seed_gap_is_the_mean_distance_between_the_two_seeds_over_datasets():
    cell = lambda f: {'final': f}                                        # noqa: E731
    cs = [cell(0.50), cell(0.40), cell(0.30), cell(0.30), cell(0.20), cell(0.40)]   # gaps 0.10, 0.00, 0.20
    assert rt.seed_gap(cs) == pytest.approx(0.10)
    assert rt.seed_gap(cs[:5] + [None]) is None                          # an incomplete cell has no gap


def test_mid_report_ends_with_the_anchored_merged_tables_and_tiny_with_both_merged_methods():
    mid, tiny = dict(rt.build({}, 'mid')), dict(rt.build({}, 'tiny'))
    assert [t for t in mid][-2:] == [t for t in mid if t.startswith(('Table 4.', 'Table 5.'))]
    head4 = next(v for t, v in mid.items() if t.startswith('Table 4.'))[0]
    assert any('Anchored, merged' in h for h in head4) and not any('Vanilla, merged' in h for h in head4)
    tiny4 = next(v for t, v in tiny.items() if t.startswith('Table 4.'))[0]
    assert any('Vanilla, merged' in h for h in tiny4) and any('Anchored, merged' in h for h in tiny4)
    assert [t for t in tiny][-1].startswith('Table 4.')


def test_mid_merged_tables_fill_from_full_item_runs_and_compare_moment_with_the_base_at_its_rate(tmp_path):
    good, bad = [i < 20 for i in range(30)], [i < 5 for i in range(30)]
    m = 'si_sd_replay_merge'
    fill(tmp_path, 'additive', 8, [good] * 6, method=m, lr=rt.lr_for(m, 'additive', 8), items_per_task=None)
    fill(tmp_path, 'moment', 8, [bad] * 6, method=m, lr=rt.lr_for(m, 'moment', 8), items_per_task=None)
    fill(tmp_path / 'tiny', 'moment', 8, [good] * 6, method=m, lr=rt.lr_for(m, 'moment', 8))   # tiny runs: not read at mid
    tables = dict(rt.build(rt.load_runs([tmp_path], 'mid'), 'mid'))
    rows = {r[0]: r for kind, r in next(v for t, v in tables.items() if t.startswith('Table 4.'))[1]
            if kind == 'row'}
    base, moment = rows[rt.BASE[0]], rows[rt.MOMENT[0]]
    assert base[4] == '66.7' and base[5] == 'reference'
    assert moment[4] == '16.7' and moment[5].startswith('-50.0') and moment[5].endswith('*')
    per_ds = {r[0]: r for kind, r in next(v for t, v in tables.items() if t.startswith('Table 5.'))[1]}
    assert per_ds[rt.MOMENT[0]][1:] == ['16.7', '16.7', '16.7'] and per_ds[rt.POLYNOMIAL[0]][1] == '-'


def test_lr_check_holds_the_rate_fixed_and_shows_the_rate_effect_on_each_arm(tmp_path):
    cell = lambda n: [i < n for i in range(30)]                          # noqa: E731
    for lr, n_base, n_sparse in ((5e-4, 10, 5), (1e-3, 20, 5)):
        fill(tmp_path, 'additive', 8, [cell(n_base)] * 6, method='si_sd_replay', lr=lr)
        fill(tmp_path, 'sparse', 8, [cell(n_sparse)] * 6, method='si_sd_replay', lr=lr, group=2, top_k=1)
    runs = rt.load_runs([tmp_path])
    head, rows = rt.lr_check_table(runs, rt.SHARED_METHODS[1:], arms=[rt.BASE, rt.SPARSE[1]])
    base, sparse = [r for _, r in rows]
    assert base[1:3] == ['33.3', '66.7'] and base[3:5] == ['reference', 'reference']
    assert base[5].startswith('+33.3') and base[5].endswith('*')         # the base likes the higher rate
    assert sparse[1:3] == ['16.7', '16.7']
    assert sparse[3].startswith('-16.7') and sparse[4].startswith('-50.0')   # base compared at the SAME rate
    assert sparse[5].startswith('+0.0') and not sparse[5].endswith('*')     # no rate effect on sparse
    assert '5e-4' in head[1] and '1e-3' in head[2]


def test_lr_check_with_vanilla_shows_the_base_at_both_rates_and_dashes_for_arms_run_at_one_rate(tmp_path):
    cell = lambda n: [i < n for i in range(30)]                          # noqa: E731
    for lr, n_base in ((5e-4, 20), (1e-3, 10)):                          # the vanilla base prefers the LOWER rate
        fill(tmp_path, 'additive', 8, [cell(n_base)] * 6, method='vanilla', lr=lr)
    fill(tmp_path, 'sparse', 8, [cell(12)] * 6, method='vanilla', lr=5e-4, group=2, top_k=1)   # one rate only
    runs = rt.load_runs([tmp_path])
    head, rows = rt.lr_check_table(runs, rt.SHARED_METHODS[:1], arms=[rt.BASE, rt.SPARSE[1]])
    base, sparse = [r for _, r in rows]
    assert base[1:3] == ['66.7', '33.3'] and base[5].startswith('-33.3') and base[5].endswith('*')
    assert sparse[1] == '40.0' and sparse[2] == '-' and sparse[4] == '-' and sparse[5] == '-'
    assert sparse[3].startswith('-26.7')                                 # against the base at the SAME rate (5e-4)


def test_mid_report_has_the_rate_check_right_after_the_same_rank_table_and_tiny_does_not():
    mid = [t for t, _ in rt.build({}, 'mid')]
    assert mid[2].startswith('Table 1c.') and mid[-1].startswith('Table 5.')
    assert not any(t.startswith('Table 1c.') for t, _ in rt.build({}, 'tiny'))


def test_combination_arm_is_paired_with_dense_of_its_active_rank_and_with_the_one_group_sparse(tmp_path):
    cell = lambda n: [i < n for i in range(30)]                          # noqa: E731
    combo, g4 = rt.SPARSE_COMBO[0], rt.SPARSE[2]
    fill(tmp_path, 'sparse', 8, [cell(21)] * 6, method='si_sd_replay', lr=1e-3, group=2, top_k=2)   # active rank 4
    fill(tmp_path, 'sparse', 8, [cell(15)] * 6, method='si_sd_replay', lr=1e-3, group=4, top_k=1)
    fill(tmp_path, 'additive', 4, [cell(18)] * 6, method='si_sd_replay', lr=1e-3)
    runs = rt.load_runs([tmp_path])
    _, rows = rt.same_rank_table(runs, rt.SHARED_METHODS[1:], rt.SPARSE + [combo])
    by_arm = {r[0]: r for _, r in rows}
    assert by_arm[combo[0]][1] == 'Additive r = 4'                      # g * top_k = 4, not g = 2
    assert by_arm[combo[0]][4].startswith('+10.0')                      # 70.0 against 60.0
    _, pair = rt.pair_table(runs, rt.SHARED_METHODS[1:], [(combo, g4)])
    assert pair[0][1][2:4] == ['70.0', '50.0'] and pair[0][1][4].startswith('+20.0')
    _, table = rt.retention_table(runs, rt.SHARED_METHODS[1:], [('Sparse', [combo])])
    assert table[1][1][1] == '8 / 4'                                    # the active rank is shown


def test_combination_arm_and_its_pairing_table_exist_at_both_scales_but_the_rate_check_at_mid_only():
    mid = [t for t, _ in rt.build({}, 'mid')]
    assert [t.split('.')[0] for t in mid[:4]] == ['Table 1', 'Table 1b', 'Table 1c', 'Table 1d']
    tiny = rt.build({}, 'tiny')
    assert [t.split('.')[0] for t, _ in tiny[:3]] == ['Table 1', 'Table 1b', 'Table 1d']
    assert not any(t.startswith('Table 1c.') for t, _ in tiny)
    for report in (rt.build({}, 'mid'), tiny):
        assert any(row[0].startswith('Sparse g = 2, top-2') for _, (_, rows) in report for kind, row in rows if kind == 'row')


def test_the_combination_and_balance_pairing_tables_have_both_methods_at_both_scales():
    for scale in ('tiny', 'mid'):
        report = dict(rt.build({}, scale))
        for prefix in ('Table 1d.',) + (('Table 1e.',) if scale == 'mid' else ()):
            head, _ = report[[t for t in report if t.startswith(prefix)][0]]
            assert sum('Vanilla' in h for h in head) >= 1 and sum('Anchored' in h for h in head) >= 1, (scale, prefix)


def test_a_balanced_router_run_is_its_own_operator_and_pairs_with_the_plain_one_at_the_same_g(tmp_path):
    cell = lambda n: [i < n for i in range(30)]                          # noqa: E731
    fill(tmp_path, 'sparse', 8, [cell(12)] * 6, method='si_sd_replay', lr=1e-3, group=1, top_k=1)
    # a balanced run of the same cell: only its manifest differs, so it must not replace the plain run
    for i, ds in enumerate(rt.DATASETS):
        for j, seed in enumerate(rt.SEEDS):
            write_run(tmp_path, ds, 'si_sd_replay', 'sparse', 8, seed, cell(21), lr=1e-3, group=1, top_k=1,
                      name=f'bal-{ds}-{seed}')
            man = tmp_path / f'bal-{ds}-{seed}' / f'seed_{seed}' / 'manifest.json'
            m = json.loads(man.read_text())
            m['route_balance'] = 0.002
            man.write_text(json.dumps(m))
    runs = rt.load_runs([tmp_path])
    assert len(runs) == 12 and {k[2] for k in runs} == {'sparse', 'sparse_bal'}
    assert rt.lr_for('si_sd_replay', 'sparse_bal', 8) == 1e-3 and rt.lr_for('vanilla', 'sparse_bal', 8) == 5e-4
    _, rows = rt.pair_table(runs, rt.SHARED_METHODS[1:], [(rt.SPARSE_BAL[0], rt.SPARSE[0])])
    row = rows[0][1]
    assert row[2:4] == ['70.0', '40.0'] and row[4].startswith('+30.0') and row[4].endswith('*')


def test_the_balanced_router_rows_and_table_exist_at_mid_scale_only():
    assert [t.split('.')[0] for t in [t for t, _ in rt.build({}, 'mid')][:5]] == [
        'Table 1', 'Table 1b', 'Table 1c', 'Table 1d', 'Table 1e']
    tiny = rt.build({}, 'tiny')
    assert not any(t.startswith('Table 1e.') for t, _ in tiny)
    assert not any('balanced' in row[0] for _, (_, rows) in tiny for kind, row in rows if kind == 'row')


def test_rate_labels_keep_2p5e_minus_4():
    assert [rt.lr_text(x) for x in (2.5e-4, 5e-4, 1e-3, 3e-3)] == ['2.5e-4', '5e-4', '1e-3', '3e-3']


def test_vanilla_rate_sweep_reads_each_arm_at_every_rate_it_ran_and_compares_with_the_base_at_the_same_rate(tmp_path):
    good, mid, bad = ([i < n for i in range(30)] for n in (20, 12, 5))
    for lr, cell in ((2.5e-4, mid), (5e-4, mid), (1e-3, bad)):          # the base: three rates
        fill(tmp_path, 'additive', 8, [cell] * 6, lr=lr, items_per_task=None)
    for lr in (2.5e-4, 5e-4):                                           # the balanced g = 1 arm: two rates
        for ds in rt.DATASETS:
            for seed in rt.SEEDS:
                name = f'bal-{ds}-{seed}-{lr}'
                write_run(tmp_path, ds, 'vanilla', 'sparse', 8, seed, good, lr=lr, group=1, top_k=1,
                          items_per_task=None, name=name)
                man = tmp_path / name / f'seed_{seed}' / 'manifest.json'
                man.write_text(json.dumps(dict(json.loads(man.read_text()), route_balance=0.002)))
    runs = rt.load_runs([tmp_path], 'mid')
    head, rows = rt.lr_sweep_table(runs, 'vanilla', [rt.BASE, rt.SPARSE_BAL[0]], rt.VANILLA_LRS)
    base, bal = [r for _, r in rows]
    assert head[1:4] == ['2.5e-4 %', '5e-4 %', '1e-3 %'] and head[-2].endswith('5e-4 minus 2.5e-4, pp [95% CI]')
    assert base[1:4] == ['40.0', '40.0', '16.7'] and base[4:7] == ['reference'] * 3
    assert base[7].startswith('+0.0') and base[8].startswith('-23.3') and base[8].endswith('*')   # the rate effects
    assert bal[1:4] == ['66.7', '66.7', '-'] and bal[6] == '-' and bal[8] == '-'               # not run at 1e-3
    assert bal[4].startswith('+26.7') and bal[4].endswith('*')                                  # against the base at 2.5e-4
    assert any(t.startswith('Table 1f.') for t, _ in rt.build(runs, 'mid'))
