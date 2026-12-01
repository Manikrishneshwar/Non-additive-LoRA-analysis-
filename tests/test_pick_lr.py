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
