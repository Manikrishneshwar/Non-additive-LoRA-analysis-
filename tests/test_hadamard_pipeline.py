import pytest
import torch

import json

from scripts.compare_paired import compare, item_correctness, load_runs, parse_arm
from scripts.make_grid import PLATFORMS, TEAM_LRS, TIERS, jobs_for, sbatch_command
from scripts.pick_lr import at_top_edge
from scripts.realized_rank import rank_stats, update_singular_values

DATASETS = ['symbol_qa', 'llm_qa', 'real_qa']
MODEL = 'qwen3-1.7b'


def test_hadamard_main_grid_covers_four_settings_two_seeds():
    jobs = jobs_for('hadamard', DATASETS, 'tiny', platform='coe', model=MODEL)
    assert len(jobs) == 3 * 4 * 2
    assert len({j['key'] for j in jobs}) == len(jobs)
    assert {j['env']['OPERATOR'] for j in jobs} == {'hadamard'}
    assert all(j['env']['RANK'] == '8' for j in jobs)
    assert all(j['env'].get('PRUNE_CHECKPOINTS') == '1' for j in jobs if 'merge' in j['method'])
    assert all(j['template'] == 'slurm/run_coe.sbatch' for j in jobs)


def test_hadamard_main_grid_matches_the_base_run_layout():
    """had_r8 and the base add_r8 differ only in the operator part of the run path."""
    had = {(j['dataset'], j['method'], j['seed']): j['key']
           for j in jobs_for('hadamard', DATASETS, 'tiny', model=MODEL)}
    base = {(j['dataset'], j['method'], j['seed']): j['key']
            for j in jobs_for('base', DATASETS, 'tiny', model=MODEL)}
    assert had.keys() == base.keys()
    for cell, key in had.items():
        assert key.replace('/hadamard/', '/additive/') == base[cell]


def test_hadamard_lr_sweep_is_on_dev_tasks_with_distinct_dirs_and_names():
    jobs = jobs_for('had_lr', DATASETS, 'tiny', platform='coe', model=MODEL)
    assert len(jobs) == 3 * 2 * len(TEAM_LRS)
    assert all(j['task_offset'] == 50 and '_o50' in j['key'] for j in jobs)
    assert len({j['key'] for j in jobs}) == len({j['name'] for j in jobs}) == len(jobs)
    assert {float(j['env']['LR']) for j in jobs} == set(TEAM_LRS)


def test_hadamard_gets_the_same_lr_grid_as_every_other_arm():
    """No head start in tuning: the same rates as the base's and sparse's sweep."""
    assert TIERS['had_lr']['lrs'] == TIERS['lr']['lrs'] == TEAM_LRS
    assert TIERS['had_lr']['methods'] == TIERS['lr']['methods']
    assert TIERS['had_lr']['task_offset'] == TIERS['lr']['task_offset']


def test_pick_lr_asks_to_extend_only_when_the_top_rate_clearly_wins():
    assert at_top_edge({5e-4: 0.2, 1e-3: 0.5}, 1e-3) == 2e-3
    assert at_top_edge({5e-4: 0.5, 1e-3: 0.2}, 5e-4) is None
    assert at_top_edge({5e-4: 0.49, 1e-3: 0.5}, 5e-4) is None   # tie keeps the default


def test_hadamard_smoke_uses_every_item_and_both_allocations():
    jobs = jobs_for('had_smoke', platform='coe', model=MODEL)
    assert {j['method'] for j in jobs} == {'si_sd_replay', 'si_sd_replay_merge'}
    # additive runs the identical jobs on the same hardware, for a like-for-like cost
    for method in ('si_sd_replay', 'si_sd_replay_merge'):
        pair = [j for j in jobs if j['method'] == method]
        assert {j['env']['OPERATOR'] for j in pair} == {'hadamard', 'additive'}
        assert len({j['template'] for j in pair}) == 1
    assert all('ITEMS_PER_TASK' not in j['env'] and j['env']['N_TASKS'] == '2' for j in jobs)


def test_coe_platform_and_gres_override():
    assert PLATFORMS['coe']['max_hours'] is None
    job = jobs_for('had_smoke', platform='coe', model=MODEL)[0]
    cmd = sbatch_command(job, 'gpu:l40s:1')
    assert '--gres=gpu:l40s:1' in cmd and cmd[-1] == 'slurm/run_coe.sbatch'
    assert not any(c.startswith('--gres') for c in sbatch_command(job))


def test_rank_stats_on_known_spectra():
    stats = rank_stats(torch.tensor([3.0, 2.0, 1.0, 0.0, 0.0]))
    assert stats['numerical'] == 3
    assert abs(stats['stable'] - 14 / 9) < 1e-9
    flat = rank_stats(torch.ones(8))
    assert abs(flat['effective'] - 8) < 1e-9 and flat['energy99'] == 8
    assert rank_stats(torch.zeros(4))['numerical'] == 0


def test_hadamard_update_is_high_rank_and_additive_is_not():
    g = torch.Generator().manual_seed(0)
    W = torch.randn(64, 96, generator=g, dtype=torch.float64)
    A = torch.randn(4, 96, generator=g, dtype=torch.float64)
    B = torch.randn(64, 4, generator=g, dtype=torch.float64)
    additive = rank_stats(update_singular_values(W, A, B, 2.0, 'additive'))
    hadamard = rank_stats(update_singular_values(W, A, B, 2.0, 'hadamard'))
    assert additive['numerical'] == 4
    assert hadamard['numerical'] == 64


def fake_run(root, operator, seed, correct_final, lr=5e-4, method='vanilla', dataset='symbol_qa'):
    """A finished 2-task run; correct_final: {(task, id): bool} at the last checkpoint."""
    run = root / dataset / method / operator / f'lr{lr:g}' / f'seed_{seed}'
    (run / 'results' / f'seed_{seed}').mkdir(parents=True)
    manifest = dict(dataset=dataset, method=method, operator=operator, rank=8, seed=seed, lr=lr,
                    n_tasks=2, items_per_task=2, model='m', placement='all', task_offset=0)
    (run / 'manifest.json').write_text(json.dumps(manifest))
    detail = []
    for after in (0, 1):
        for task in (0, 1):
            recs = [dict(id=i, correct=correct_final[(task, i)] if after == 1 else True)
                    for (t, i) in correct_final if t == task]
            detail.append(dict(after_task=after, eval_task=task, results=recs))
    results = dict(evaluated_checkpoints=[0, 1], detail_log=detail)
    (run / 'results' / f'seed_{seed}' / 'results.json').write_text(json.dumps(results))
    (run / 'stages.jsonl').write_text(json.dumps(dict(stage='train', wall_seconds=3600)) + '\n')
    return run


def test_item_correctness_reads_final_and_immediate():
    detail = [dict(after_task=0, eval_task=0, results=[dict(id='a', correct=True)]),
              dict(after_task=1, eval_task=0, results=[dict(id='a', correct=False)]),
              dict(after_task=1, eval_task=1, results=[dict(id='b', correct=True)])]
    res = dict(evaluated_checkpoints=[0, 1], detail_log=detail)
    assert item_correctness(res, 'final') == {(0, 'a'): False, (1, 'b'): True}
    assert item_correctness(res, 'immediate') == {(0, 'a'): True, (1, 'b'): True}


def test_paired_comparison_counts_and_difference(tmp_path):
    items = [(0, 'a'), (0, 'b'), (1, 'c'), (1, 'd')]
    for seed in (41, 42):
        fake_run(tmp_path, 'hadamard', seed, {k: True for k in items})
        fake_run(tmp_path, 'additive', seed, {k: k[0] == 1 for k in items})
    report = compare(load_runs(tmp_path), parse_arm('hadamard:8'), parse_arm('additive:8'))
    r = report['vanilla']
    assert (r['wins'], r['losses'], r['ties_right'], r['ties_wrong']) == (4, 0, 4, 0)
    diff, lo, hi, n = r['rows']['pooled']
    assert n == 4 and abs(diff - 0.5) < 1e-9 and lo <= diff <= hi
    assert r['cost']['variant']['hours'] == 1.0


def test_paired_comparison_refuses_ambiguous_learning_rates(tmp_path):
    items = {(0, 'a'): True, (1, 'b'): False}
    fake_run(tmp_path, 'hadamard', 41, items, lr=5e-4)
    fake_run(tmp_path, 'hadamard', 41, items, lr=1e-3)
    fake_run(tmp_path, 'additive', 41, items)
    import pytest
    with pytest.raises(SystemExit):
        compare(load_runs(tmp_path), parse_arm('hadamard:8'), parse_arm('additive:8'))
    report = compare(load_runs(tmp_path), parse_arm('hadamard:8'), parse_arm('additive:8'),
                     variant_lr=1e-3)
    assert report['vanilla']['pairs'] == [('symbol_qa', 41, 1e-3, 5e-4)]


def test_cost_reported_tiers_stay_on_a100_on_coe():
    import pytest
    from scripts.make_grid import check_gres
    for tier in ('hadamard', 'had_ranks', 'had_smoke', 'base'):
        with pytest.raises(SystemExit):
            check_gres(tier, 'coe', 'gpu:l40s:1')
        check_gres(tier, 'coe', None)            # template default: A100
        check_gres(tier, 'coe', 'gpu:a100:1')
    check_gres('had_lr', 'coe', 'gpu:l40s:1')    # dev-task sweep: L40S allowed
    jobs = jobs_for('hadamard', DATASETS, 'tiny', platform='coe', model=MODEL)
    assert all('a100' in open(j['template']).read() for j in jobs)


def test_had_lr_merged_matches_the_merged_base_sweep_settings():
    # hadamard merged gets its own dev-task rate, like add_r8 merged (lr_merged tier)
    t, base = TIERS['had_lr_merged'], TIERS['lr_merged']
    assert t['methods'] == base['methods']
    assert t['lrs'] == base['lrs'] == TEAM_LRS
    assert t['task_offset'] == base['task_offset'] and t['seeds'] == base['seeds']


def test_methods_filter_splits_the_main_grid_per_method():
    jobs = jobs_for('hadamard', DATASETS, 'tiny', lrs=[5e-3], methods=['vanilla'],
                    platform='coe', model=MODEL)
    assert len(jobs) == len(DATASETS) * 2                 # 3 datasets x 2 seeds
    assert {j['env']['METHOD'] for j in jobs} == {'vanilla'}
    with pytest.raises(ValueError):
        jobs_for('had_lr', DATASETS, 'tiny', methods=['merge'], platform='coe', model=MODEL)
