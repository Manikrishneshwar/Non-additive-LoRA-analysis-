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


def test_methods_can_prefer_different_rates_when_kept_apart(tmp_path):
    """Anchored runs may want 1e-3 while vanilla keeps 5e-4; pooling hides that."""
    from scripts.pick_lr import summarize_by_method

    def run(name, method, lr, final):
        write_run(tmp_path, name, lr, final)
        manifest = tmp_path / name / 'manifest.json'
        manifest.write_text(json.dumps(dict(json.loads(manifest.read_text()), method=method)))

    run('v-lo', 'vanilla', 5e-4, 0.45); run('v-hi', 'vanilla', 1e-3, 0.20)
    run('a-lo', 'si_sd_replay', 5e-4, 0.25); run('a-hi', 'si_sd_replay', 1e-3, 0.50)
    rows = load(tmp_path)
    by_method = {g[0]: choose(s)[0] for g, s in summarize_by_method(rows).items()}
    assert by_method == {'vanilla': 5e-4, 'si_sd_replay': 1e-3}


def test_command_prints_every_section_including_the_per_method_one(tmp_path, monkeypatch, capsys):
    """The per-method printer once unpacked 6 fields while the family key had grown to 10 (the
    moment-gate settings), so the command died after its second section."""
    from scripts.pick_lr import main
    spec = dict(moment_beta=0.95, moment_penalty=0.5, moment_floor=0.05, moment_normalize=False)
    write_merged(tmp_path, 'add-lo', 5e-4, 0.4, 'merge', operator='additive')
    write_merged(tmp_path, 'add-hi', 1e-3, 0.5, 'merge', operator='additive')
    write_merged(tmp_path, 'mom-lo', 5e-4, 0.3, 'merge', operator='moment', **spec)
    write_merged(tmp_path, 'mom-hi', 1e-3, 0.6, 'merge', operator='moment', **spec)
    monkeypatch.setattr('sys.argv', ['pick_lr.py', str(tmp_path), '--methods', 'merge'])
    main()
    out = capsys.readouterr().out
    last = out.split('per arm family and method')[1]
    assert 'merge' in last and 'moment r8' in last and '(b0.95 p0.5 f0.05)' in last
    assert last.count('-> use') == 2


def test_acquisition_gate_refuses_a_rate_that_does_not_learn():
    from scripts.pick_lr import next_step
    # hadamard dev sweep, 2026-12-03: both rates ~0 acquisition -> no pick, extend upward
    assert next_step({5e-4: 0.0, 1e-3: 0.013}, {5e-4: 0.0, 1e-3: 0.017}, 0.10) == (None, 2e-3)
    # only the top rate learns: pick it and keep extending
    assert next_step({5e-4: 0.0, 1e-3: 0.2}, {5e-4: 0.0, 1e-3: 0.4}, 0.10) == (1e-3, 2e-3)
    # every rate learns and they tie: the gate changes nothing, the paper's rate stays
    assert next_step({5e-4: 0.40, 1e-3: 0.41}, {5e-4: 0.9, 1e-3: 0.9}, 0.10) == (5e-4, None)
    # a learning rate below a non-learning one is still chosen; no extension
    assert next_step({5e-4: 0.3, 1e-3: 0.0}, {5e-4: 0.5, 1e-3: 0.0}, 0.10) == (5e-4, None)


def test_acquisition_gate_is_off_by_default():
    from scripts.pick_lr import next_step, choose
    # without --min-acq the team rule is unchanged: 0.00 vs 0.013 is a tie, the paper's rate stays
    scores = {5e-4: 0.0, 1e-3: 0.013}
    assert next_step(scores, {5e-4: 0.0, 1e-3: 0.017}) == (choose(scores)[0], None)
    assert next_step(scores, {}) == (5e-4, None)
