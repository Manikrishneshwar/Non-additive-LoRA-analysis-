import json

from scripts.pick_lr import choose, load, summarize


def write_run(root, name, lr, final, offset=50, operator='sparse', dataset='symbol_qa', seed=41):
    d = root / name
    (d / 'results' / f'seed_{seed}').mkdir(parents=True)
    (d / 'manifest.json').write_text(json.dumps({
        'dataset': dataset, 'method': 'vanilla', 'operator': operator, 'rank': 8,
        'group_size': 2, 'top_k': 1, 'model': 'Qwen/Qwen3-1.7B-Base', 'lr': lr, 'seed': seed,
        'task_offset': offset}))
    (d / 'results' / f'seed_{seed}' / 'results.json').write_text(json.dumps({'avg_final_accuracy': final}))


def test_only_dev_task_runs_are_considered(tmp_path):
    write_run(tmp_path, 'dev', 1e-3, 0.5, offset=50)
    write_run(tmp_path, 'report', 5e-4, 0.9, offset=0)  # a report run must never steer tuning
    assert [r['lr'] for r in load(tmp_path)] == [1e-3]


def test_unfinished_runs_are_skipped(tmp_path):
    d = tmp_path / 'unfinished'
    d.mkdir()
    (d / 'manifest.json').write_text(json.dumps({'task_offset': 50, 'seed': 41, 'lr': 1e-3}))
    assert load(tmp_path) == []


def test_clear_winner_is_chosen():
    assert choose({5e-4: 0.30, 1e-3: 0.50}) == (1e-3, False)


def test_tie_prefers_the_papers_rate_so_noise_does_not_move_us():
    assert choose({5e-4: 0.40, 1e-3: 0.41}) == (5e-4, True)
    assert choose({1e-3: 0.41, 2e-3: 0.40}) == (1e-3, True)  # no default among the near-best: lowest


def test_families_pool_over_datasets(tmp_path):
    for ds, lo, hi in (('symbol_qa', 0.20, 0.60), ('llm_qa', 0.30, 0.50)):
        write_run(tmp_path, f'{ds}-lo', 5e-4, lo, dataset=ds)
        write_run(tmp_path, f'{ds}-hi', 1e-3, hi, dataset=ds)
    _, families = summarize(load(tmp_path))
    (scores,) = families.values()
    assert abs(scores[5e-4] - 0.25) < 1e-9 and abs(scores[1e-3] - 0.55) < 1e-9
    assert choose(scores)[0] == 1e-3


def write_merged(root, name, lr, final, method, operator='moment', **extra):
    d = root / name
    (d / 'results' / 'seed_41').mkdir(parents=True)
    manifest = {'dataset': 'symbol_qa', 'method': method, 'operator': operator, 'rank': 8,
                'group_size': 1, 'top_k': 1, 'model': 'Qwen/Qwen3-1.7B-Base', 'lr': lr,
                'seed': 41, 'task_offset': 50}
    manifest.update(extra)
    (d / 'manifest.json').write_text(json.dumps(manifest))
    (d / 'results' / 'seed_41' / 'results.json').write_text(json.dumps({'avg_final_accuracy': final}))


def test_methods_filter_keeps_only_merged_runs(tmp_path):
    write_merged(tmp_path, 'shared', 1e-3, 0.9, 'vanilla', operator='additive')
    write_merged(tmp_path, 'merged', 5e-4, 0.4, 'merge', operator='additive')
    rows = load(tmp_path, methods=['merge', 'si_sd_replay_merge'])
    assert [r['method'] for r in rows] == ['merge']


def test_moment_gate_ablation_is_not_pooled_with_the_spec_gates(tmp_path):
    spec = dict(moment_beta=0.95, moment_penalty=0.5, moment_floor=0.05, moment_normalize=False)
    write_merged(tmp_path, 'spec', 5e-4, 0.4, 'merge', **spec)
    write_merged(tmp_path, 'norm', 5e-4, 0.6, 'merge', **dict(spec, moment_normalize=True))
    _, families = summarize(load(tmp_path))
    assert len(families) == 2


def test_accumulated_runs_pool_into_their_family_but_keep_their_own_cell(tmp_path):
    write_merged(tmp_path, 'batch8', 5e-4, 0.4, 'merge', operator='additive')  # no field: batch 8
    write_merged(tmp_path, 'ub4', 5e-4, 0.6, 'si_sd_replay_merge', operator='additive',
                 micro_batch=4)
    write_merged(tmp_path, 'ub4-again', 5e-4, 0.2, 'merge', operator='additive', micro_batch=4)
    cells, families = summarize(load(tmp_path))
    assert len(cells) == 3  # merge at 8, merge at 4 and the anchored run never share a cell
    (scores,) = families.values()  # one arm family: same operator, same 8 items per step
    assert abs(scores[5e-4] - 0.4) < 1e-9
