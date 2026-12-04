from scripts.make_grid import (ARMS, DATASET_ITEMS, DEFAULT_TASKS, estimate_hours, jobs_for,
                               sbatch_command, time_limit)
from scripts.run_experiment import DEFAULT_LR


def test_minimum_tier_size_and_unique_run_dirs():
    jobs = jobs_for('minimum')
    assert len(jobs) == 3 * 2 * 3  # arms x methods x seeds
    assert len({j['key'] for j in jobs}) == len(jobs)
    assert all(j['env']['N_TASKS'] == str(DEFAULT_TASKS) for j in jobs)
    assert all('ITEMS_PER_TASK' not in j['env'] for j in jobs)


def test_tiny_scale_covers_all_datasets_with_30_items_each():
    jobs = jobs_for('lean', datasets=list(DATASET_ITEMS), scale='tiny')
    assert len(jobs) == 3 * 2 * 2 * 2  # datasets x arms x methods x seeds (2 seeds)
    assert len({j['key'] for j in jobs}) == len(jobs)
    assert {j['env']['ITEMS_PER_TASK'] for j in jobs} == {'6'}
    assert all('_T5_n6' in j['key'] for j in jobs)
    assert int(jobs[0]['env']['N_TASKS']) * int(jobs[0]['env']['ITEMS_PER_TASK']) == 30


def test_horizons_and_item_counts_do_not_share_a_run_directory():
    """A 2-task smoke run once shared a path with the 5-task run (and would have
    been skipped by --skip-done)."""
    smoke = jobs_for('smoke')[0]
    same = next(j for j in jobs_for('minimum')
                if (j['arm'], j['method'], j['seed']) == (smoke['arm'], smoke['method'], smoke['seed']))
    tiny = next(j for j in jobs_for('minimum', scale='tiny')
                if (j['arm'], j['method'], j['seed']) == (smoke['arm'], smoke['method'], smoke['seed']))
    assert len({smoke['key'], same['key'], tiny['key']}) == 3


def test_sparse_top1_and_top2_do_not_collide():
    jobs = jobs_for('target')
    sparse = [j['key'] for j in jobs if j['arm'].startswith('sparse')]
    assert len(sparse) == len(set(sparse)) == 2 * 2 * 3


def test_rank_controls_get_distinct_dirs():
    keys = {j['key'] for j in jobs_for('target') if j['arm'].startswith('add_')}
    assert len(keys) == 3 * 2 * 3


def test_lr_sweep_gets_distinct_dirs():
    jobs = jobs_for('lean', lrs=[DEFAULT_LR, 1e-3])
    assert len(jobs) == 2 * 2 * 2 * 2
    assert len({j['key'] for j in jobs}) == len(jobs)


def test_parity_pairs_additive_r8_with_all_groups_active():
    by_arm = {j['arm']: j for j in jobs_for('parity')}
    assert by_arm['add_r8']['env']['OPERATOR'] == 'additive'
    sparse = by_arm['sparse_all']['env']
    assert sparse['OPERATOR'] == 'sparse' and sparse['RANK'] == '8'
    assert int(sparse['TOP_K']) == int(sparse['RANK']) // int(sparse['GROUP_SIZE'])


def test_parity_and_smoke_ignore_scale_seeds():
    assert {j['seed'] for j in jobs_for('parity', scale='tiny')} == {41}
    assert {j['seed'] for j in jobs_for('smoke', scale='tiny')} == {41}


def test_smoke_is_one_anchored_two_task_full_item_job():
    (job,) = jobs_for('smoke')
    assert job['env']['N_TASKS'] == '2' and job['method'] == 'si_sd_replay'
    assert 'ITEMS_PER_TASK' not in job['env']


def test_command_exports_settings_and_caps_time():
    (job,) = jobs_for('smoke')
    cmd = sbatch_command(job)
    export = next(c for c in cmd if c.startswith('--export='))
    for needle in ('OPERATOR=sparse', 'TOP_K=1', 'GROUP_SIZE=2', 'METHOD=si_sd_replay'):
        assert needle in export
    assert cmd[-1] == 'slurm/run_operator.sbatch'
    assert time_limit(0.3) == '01:00:00' and time_limit(2.0) == '05:00:00'
    tiny_export = next(c for c in sbatch_command(jobs_for('lean', scale='tiny')[0])
                       if c.startswith('--export='))
    assert 'ITEMS_PER_TASK=6' in tiny_export


def test_skipjack_platform_uses_its_template_and_respects_the_4_hour_cap():
    jobs = jobs_for('minimum', datasets=list(DATASET_ITEMS), scale='tiny', platform='skipjack')
    assert {j['template'] for j in jobs} == {'slurm/run_skipjack.sbatch'}
    assert all(sbatch_command(j)[-1] == 'slurm/run_skipjack.sbatch' for j in jobs)
    assert all(int(j['time'][:2]) <= 4 for j in jobs)
    assert all(j['fits'] for j in jobs)  # every tiny run fits one 4 h job on a slice
    clsp = jobs_for('minimum', datasets=list(DATASET_ITEMS), scale='tiny', platform='clsp')
    assert all(abs(s['hours_here'] / c['est'] - 3.5) < 1e-9 for s, c in zip(jobs, clsp))
    assert all(s['key'] == c['key'] for s, c in zip(jobs, clsp))  # same runs, same paths


def test_time_limit_never_exceeds_a_platform_cap():
    assert time_limit(10.0, max_hours=4) == '04:00:00'
    assert time_limit(0.2, max_hours=4) == '01:00:00'


def test_estimates_grow_with_anchors_and_horizon():
    assert estimate_hours('si_sd_replay', 'additive', 5) > estimate_hours('vanilla', 'additive', 5)
    assert estimate_hours('vanilla', 'additive', 10) > 2 * estimate_hours('vanilla', 'additive', 5) * 0.9
    assert estimate_hours('vanilla', 'sparse', 5) > estimate_hours('vanilla', 'additive', 5)


def test_merged_without_anchors_is_not_priced_as_anchored():
    plain = estimate_hours('vanilla', 'additive', 5, items=6)
    merged = estimate_hours('merge', 'additive', 5, items=6)
    anchored_merged = estimate_hours('si_sd_replay_merge', 'additive', 5, items=6)
    assert plain < merged < 0.75 * anchored_merged  # merge adds only checkpoint cost


def test_fewer_items_saves_little_because_cost_is_mostly_fixed():
    """Replay generation and model loads do not shrink with the data."""
    full = estimate_hours('si_sd_replay', 'additive', 5, items=100)
    tiny = estimate_hours('si_sd_replay', 'additive', 5, items=6)
    assert tiny < full and tiny > 0.55 * full


def test_model_choice_changes_the_run_path_and_the_environment():
    base = jobs_for('lean')[0]
    small = jobs_for('lean', model='qwen3-1.7b')[0]
    assert 'MODEL' not in base['env']  # 4B stays the default and its paths do not move
    assert small['env']['MODEL'] == 'Qwen/Qwen3-1.7B-Base'
    assert small['key'] != base['key'] and 'qwen3-1.7b-base' in small['key']


def test_smaller_model_saves_less_than_its_size_ratio():
    """Replay generation, kernel launches and the logits do not shrink with parameters."""
    big = estimate_hours('si_sd_replay', 'additive', 5, 6, model='qwen3-4b')
    mid = estimate_hours('si_sd_replay', 'additive', 5, 6, model='qwen3-1.7b')
    small = estimate_hours('si_sd_replay', 'additive', 5, 6, model='qwen3-0.6b')
    assert big > mid > small
    assert mid > 0.4 * big  # 1.7B is 0.43x the parameters but nowhere near 0.43x the hours


def test_sparse_all_matches_stored_rank():
    operator, rank, group, top_k = ARMS['sparse_all']
    assert operator == 'sparse' and top_k * group == rank


def test_rank_sweep_pairs_each_sparse_group_size_with_a_dense_control_of_that_rank():
    """Top-1 over groups of g activates rank g, so dense rank g is its active-rank control."""
    jobs = jobs_for('ranks', datasets=list(DATASET_ITEMS), scale='tiny')
    assert len(jobs) == 7 * 2 * 2 * 3  # arms x methods x seeds x datasets
    assert len({j['key'] for j in jobs}) == len(jobs)
    arms = {j['arm']: j['env'] for j in jobs}
    for g in (1, 2, 4):
        sparse, dense = arms[f'sparse_g{g}'], arms[f'add_r{g}']
        assert (sparse['OPERATOR'], sparse['RANK'], sparse['GROUP_SIZE'], sparse['TOP_K']) == \
            ('sparse', '8', str(g), '1')
        assert (dense['OPERATOR'], dense['RANK']) == ('additive', str(g))
    assert arms['add_r8']['RANK'] == '8'  # the stored-parameter control


def test_merged_tier_gives_orthogonal_a_parameter_matched_control_and_stays_capped_at_r8():
    jobs = jobs_for('merged', datasets=list(DATASET_ITEMS), scale='tiny')
    assert len(jobs) == 2 * 2 * 2 * 3  # arms x merged methods x seeds x datasets
    assert {j['method'] for j in jobs} == {'merge', 'si_sd_replay_merge'}
    assert {int(j['env']['RANK']) for j in jobs} == {4, 8}
    assert all(int(arm[1]) <= 8 for arm in ARMS.values())  # nothing above r=8 anywhere
    assert len({j['key'] for j in jobs}) == len(jobs)


def test_lr_tier_tunes_on_dev_tasks_with_two_learning_rates():
    jobs = jobs_for('lr', datasets=list(DATASET_ITEMS), scale='tiny', model='qwen3-1.7b')
    assert len(jobs) == 3 * 2 * 2 * 3  # arms x methods x learning rates x datasets, one seed
    assert {j['env']['TASK_OFFSET'] for j in jobs} == {'50'}
    assert {j['env']['LR'] for j in jobs} == {'0.0005', '0.001'}
    assert len({j['key'] for j in jobs}) == len(jobs) and all('_o50' in j['key'] for j in jobs)
    report = jobs_for('ranks', datasets=list(DATASET_ITEMS), scale='tiny', model='qwen3-1.7b')
    assert not {j['key'] for j in jobs} & {j['key'] for j in report}  # never the same directory


def test_jobs_carry_the_task_offset_so_dev_subsets_get_prebuilt():
    assert {j['task_offset'] for j in jobs_for('lr', scale='tiny')} == {50}
    assert {j['task_offset'] for j in jobs_for('ranks', scale='tiny')} == {0}


def test_lr_tier_needs_a_subset_scale():
    import pytest
    with pytest.raises(ValueError):
        jobs_for('lr', scale='mid')


def test_arms_filter_splits_a_tier_between_people_without_changing_run_paths():
    whole = {j['key']: j for j in jobs_for('lr', scale='tiny')}
    base = jobs_for('lr', scale='tiny', arms=['add_r8'])
    mine = jobs_for('lr', scale='tiny', arms=['add_r2', 'sparse_g2'])
    assert {j['arm'] for j in base} == {'add_r8'} and {j['arm'] for j in mine} == {'add_r2', 'sparse_g2'}
    assert {j['key'] for j in base} | {j['key'] for j in mine} == set(whole)  # together: the tier
    assert not {j['key'] for j in base} & {j['key'] for j in mine}  # and nothing runs twice


def test_unknown_arm_for_a_tier_is_an_error():
    import pytest
    with pytest.raises(ValueError):
        jobs_for('base', scale='tiny', arms=['sparse_g2'])


def test_base_tier_is_additive_r8_in_all_four_settings_and_prunes_merged_checkpoints():
    jobs = jobs_for('base', datasets=list(DATASET_ITEMS), scale='tiny', model='qwen3-1.7b')
    assert len(jobs) == 4 * 2 * 3  # settings x seeds x datasets
    assert {j['method'] for j in jobs} == {'vanilla', 'si_sd_replay', 'merge', 'si_sd_replay_merge'}
    for j in jobs:
        assert ('PRUNE_CHECKPOINTS' in j['env']) == ('merge' in j['method'])


def test_pilot_is_one_plain_additive_tiny_run_on_the_chosen_model():
    (job,) = jobs_for('pilot', datasets=['symbol_qa'], scale='tiny', model='qwen3-1.7b')
    assert job['arm'] == 'add_r8' and job['method'] == 'vanilla' and job['seed'] == 41
    assert job['env']['ITEMS_PER_TASK'] == '6' and job['env']['MODEL'] == 'Qwen/Qwen3-1.7B-Base'


def test_one_group_sparse_is_a_parity_arm_not_part_of_the_sweep():
    assert 'sparse_g8' in {j['arm'] for j in jobs_for('parity')}
    assert 'sparse_g8' not in {j['arm'] for j in jobs_for('ranks')}
    operator, rank, group, top_k = ARMS['sparse_g8']
    assert group == rank and top_k == 1  # one group of rank 8, always active


def test_moment_tier_runs_merged_settings_only():
    jobs = jobs_for('moment', datasets=list(DATASET_ITEMS), scale='tiny')
    assert len(jobs) == 3 * 2 * 2  # datasets x merged settings x seeds
    assert len({j['key'] for j in jobs}) == len(jobs)
    assert {j['method'] for j in jobs} == {'merge', 'si_sd_replay_merge'}
    assert {j['env']['OPERATOR'] for j in jobs} == {'moment'}
    assert all(j['env']['PRUNE_CHECKPOINTS'] == '1' for j in jobs)
    assert all('GROUP_SIZE' not in j['env'] for j in jobs)


def test_moment_and_merged_base_share_every_setting_but_the_operator():
    moment = {(j['dataset'], j['method'], j['seed']): j['key']
              for j in jobs_for('moment', datasets=list(DATASET_ITEMS), scale='tiny')}
    base = {(j['dataset'], j['method'], j['seed']): j['key']
            for j in jobs_for('base', datasets=list(DATASET_ITEMS), scale='tiny')
            if 'merge' in j['method']}
    assert moment.keys() == base.keys()  # every moment run has its additive r=8 pair
    for cell, key in moment.items():
        assert key.replace('/moment/', '/additive/') == base[cell]


def test_lr_merged_tier_tunes_moment_and_its_base_on_dev_tasks():
    jobs = jobs_for('lr_merged', datasets=list(DATASET_ITEMS), scale='tiny')
    assert len(jobs) == 3 * 2 * 2 * 2  # datasets x arms x merged settings x rates, one seed
    assert len({j['key'] for j in jobs}) == len(jobs)
    assert {j['arm'] for j in jobs} == {'add_r8', 'moment_r8'}
    assert {j['method'] for j in jobs} == {'merge', 'si_sd_replay_merge'}
    assert all(j['env']['TASK_OFFSET'] == '50' and '_o50' in j['key'] for j in jobs)
    assert {j['env']['LR'] for j in jobs} == {'0.0005', '0.001'}


# --- anchored micro-batch, settings filter, queue files ---------------------------

import pytest  # noqa: E402

from scripts.make_grid import queue_line, write_queue  # noqa: E402


def test_anchored_micro_batch_only_touches_anchored_jobs():
    plain = {j['key']: j for j in jobs_for('lr_merged', datasets=list(DATASET_ITEMS), scale='tiny')}
    accum = jobs_for('lr_merged', datasets=list(DATASET_ITEMS), scale='tiny',
                     anchored_micro_batch=4)
    assert len(accum) == len(plain)
    for j in accum:
        if j['method'] == 'merge':  # fits at batch 8: same run, same directory as before
            assert j['key'] in plain and 'MICRO_BATCH' not in j['env']
        else:
            assert j['env']['MICRO_BATCH'] == '4' and '_ub4' in j['key']
            assert j['key'].replace('_ub4', '') in plain


def test_anchored_micro_batch_must_divide_the_batch():
    with pytest.raises(ValueError, match='micro-batch'):
        jobs_for('moment', scale='tiny', anchored_micro_batch=3)


def test_methods_filter_keeps_only_the_named_settings_of_the_tier():
    jobs = jobs_for('lr_merged', datasets=list(DATASET_ITEMS), scale='tiny', methods=['merge'])
    assert len(jobs) == 3 * 2 * 2 and {j['method'] for j in jobs} == {'merge'}
    with pytest.raises(ValueError, match='setting of tier'):
        jobs_for('lr_merged', scale='tiny', methods=['vanilla'])  # not part of a merged tier


def test_queue_file_has_one_parseable_line_per_job(tmp_path):
    jobs = jobs_for('moment', datasets=['symbol_qa'], scale='tiny', platform='skipjack',
                    anchored_micro_batch=4)
    path = write_queue(jobs, tmp_path / 'q' / 'moment.txt')
    lines = path.read_text().splitlines()
    assert len(lines) == len(jobs) == 4
    for line, job in zip(lines, jobs):
        assert line == queue_line(job)
        name, done, env = line.split('|')
        assert name == job['name']
        assert done == f"{job['key']}/results/seed_{job['seed']}/results.json"
        assert dict(kv.split('=', 1) for kv in env.split()) == job['env']
