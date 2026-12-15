"""Planner, runner and report for the orthogonal arm (no GPU, no upstream clone needed)."""
import json
from types import SimpleNamespace

import pytest
import torch

from adapter_ops.operators import orthogonal_delta
from ortho import grid, report
from ortho.geometry import cayley_stats
from ortho.run import drop_weights, is_done, namespace, run_key, stages_done
from scripts.run_experiment import run_key as shared_run_key


def shared(**kw):
    base = dict(dataset='symbol_qa', method='merge', operator='additive', rank=8,
                placement='all', group_size=1, top_k=1, lr=5e-4, seed=41, n_tasks=5,
                items_per_task=6, model='Qwen/Qwen3-1.7B-Base', task_offset=0)
    base.update(kw)
    return shared_run_key(SimpleNamespace(**base))


def test_run_dirs_match_the_team_layout_for_controls():
    a = namespace(operator='additive', rank=8, method='merge')
    assert run_key(a) == shared(operator='additive')
    b = namespace(operator='additive', rank=4, method='merge', lr=1e-3, task_offset=50)
    assert run_key(b) == shared(rank=4, lr=1e-3, task_offset=50)


def test_micro_batch_suffix_sits_before_the_learning_rate_like_the_queue_branch():
    a = namespace(method='si_sd_replay_merge', micro_batch=4, lr=1e-3)
    key = run_key(a)
    assert key.split('/')[3] == 'r8_all_qwen3-1.7b-base_T5_n6_ub4_lr0.001'
    assert key.startswith('symbol_qa/si_sd_replay_merge/orthogonal/')


def test_upstream_writes_into_this_runs_directory(tmp_path, monkeypatch):
    """Regression: the shared builder used its own run key (no _ub suffix) for upstream paths."""
    import ortho.run as run_module

    def fake_commands(b, upstream):
        shared_out = tmp_path / 'shared_key'
        train = ['train.py', '--output_dir', str(shared_out / 'checkpoints'),
                 '--batch_size', '8', '--grad_accum', '1']
        evaluate = ['evaluate.py', '--checkpoint_dir', str(shared_out / 'checkpoints'),
                    '--output_dir', str(shared_out / 'results')]
        return train, evaluate, shared_out, {'data_dir': 'x'}
    monkeypatch.setattr(run_module, 'commands', fake_commands)
    upstream = tmp_path / 'cc'
    (upstream / 'experiments').mkdir(parents=True)
    (upstream / 'experiments' / 'methods.py').write_text('')
    a = namespace(method='si_sd_replay_merge', micro_batch=4, upstream=upstream,
                  output_root=tmp_path / 'runs')
    train, evaluate, out, meta = run_module.build(a)
    assert out.name == 'seed_41' and '_ub4' in str(out)
    assert train[train.index('--output_dir') + 1] == str(out / 'checkpoints')
    assert evaluate[evaluate.index('--checkpoint_dir') + 1] == str(out / 'checkpoints')
    assert evaluate[evaluate.index('--output_dir') + 1] == str(out / 'results')
    assert train[train.index('--batch_size') + 1] == '4'
    assert train[train.index('--grad_accum') + 1] == '2'
    assert meta['micro_batch'] == 4 and meta['bridge'] == 'ortho'


def test_tiers_shape():
    smoke = grid.plan('smoke')
    assert [(j.method, j.n_tasks, j.micro_batch) for j in smoke] == [
        ('merge', 2, 8), ('si_sd_replay_merge', 2, 4)]
    lr = grid.plan('lr')
    assert len(lr) == 2 * 3 * len(grid.ORTHO_LRS)
    assert all(j.task_offset == 50 and j.seed == 41 for j in lr)
    assert [j.method for j in lr][:len(lr) // 2] == ['merge'] * (len(lr) // 2)  # cheap first
    main = grid.plan('main', lr_merge=1e-3, lr_anchored=3e-3)
    assert len(main) == 2 * 3 * 2
    assert {(j.method, j.lr) for j in main} == {('merge', 1e-3), ('si_sd_replay_merge', 3e-3)}
    controls = grid.plan('controls', lr_merge=1e-3, lr_anchored=1e-3, arms=['add_r4'])
    assert {j.rank for j in controls} == {4} and all(j.operator == 'additive' for j in controls)
    with pytest.raises(ValueError, match='lr-merge'):
        grid.plan('main')


def test_anchored_runs_and_their_controls_share_the_micro_batch():
    main = grid.plan('main', lr_merge=1e-3, lr_anchored=1e-3)
    controls = grid.plan('controls', lr_merge=1e-3, lr_anchored=1e-3)
    for jobs in (main, controls):
        assert {j.micro_batch for j in jobs if j.method == 'si_sd_replay_merge'} == {4}
        assert {j.micro_batch for j in jobs if j.method == 'merge'} == {8}


@pytest.mark.parametrize('text,minutes', [('3:59:30', 239.5), ('45:00', 45), ('1-00:00:00', 1440),
                                          ('UNLIMITED', None), ('', None)])
def test_parse_time_left(text, minutes):
    assert grid.parse_time_left(text) == minutes


def test_done_detection_and_weight_cleanup(tmp_path):
    a = namespace(output_root=tmp_path)
    out = tmp_path / run_key(a)
    assert not is_done(a)
    (out / 'results' / 'seed_41').mkdir(parents=True)
    (out / 'results' / 'seed_41' / 'results.json').write_text('{}')
    assert is_done(a)
    (out / 'stages.jsonl').write_text(json.dumps({'stage': 'train', 'wall_seconds': 1}) + '\n')
    assert stages_done(out) == {'train'}
    ckpt = out / 'checkpoints' / 'seed_41' / 'after_task_4'
    ckpt.mkdir(parents=True)
    (ckpt / 'model.safetensors').write_bytes(b'x' * 100)
    (ckpt / 'config.json').write_text('{}')
    assert drop_weights(out) == 100
    assert (ckpt / 'config.json').exists() and not (ckpt / 'model.safetensors').exists()


def test_cayley_stats_match_dense_computation():
    torch.manual_seed(0)
    W, A, P = torch.randn(12, 20, dtype=torch.float64), torch.randn(4, 20), torch.randn(4, 4)
    delta = orthogonal_delta(W, A, P)
    eye = torch.eye(20, dtype=torch.float64)
    S = A.double().T @ (P - P.T).double() @ A.double()
    Q = (eye - S) @ torch.linalg.inv(eye + S)  # the proposal's definition, dense
    stats = cayley_stats(W, A, P, delta)
    assert abs(stats['rotation_fro'] - (Q - eye).norm().item()) < 1e-3 * (Q - eye).norm().item()
    assert stats['orth_error'] < 1e-4
    assert stats['rownorm_drift_max'] < 1e-5
    assert abs(stats['delta_rel'] - ((W @ Q - W).norm() / W.norm()).item()) < 1e-4


def _fake_run(root, arm, method, dataset, seed, lr, final, offset=0, micro=8):
    operator, rank = grid.ARMS[arm]
    a = namespace(output_root=root, operator=operator, rank=rank, method=method,
                  dataset=dataset, seed=seed, lr=lr, task_offset=offset, micro_batch=micro)
    out = root / run_key(a)
    (out / 'results' / f'seed_{seed}').mkdir(parents=True)
    (out / 'manifest.json').write_text(json.dumps(dict(
        dataset=dataset, method=method, operator=operator, rank=rank, seed=seed, lr=lr,
        task_offset=offset, micro_batch=micro, n_tasks=5, items_per_task=6,
        model='Qwen/Qwen3-1.7B-Base')))
    (out / 'results' / f'seed_{seed}' / 'results.json').write_text(json.dumps(dict(
        avg_final_accuracy=final, avg_immediate_accuracy=final + 0.2, avg_forgetting=0.1)))


def test_report_picks_per_method_and_pairs_controls(tmp_path, capsys):
    for d in ('symbol_qa', 'llm_qa', 'real_qa'):
        _fake_run(tmp_path, 'orth_r8', 'merge', d, 41, 5e-4, 0.20, offset=50)
        _fake_run(tmp_path, 'orth_r8', 'merge', d, 41, 1e-2, 0.40, offset=50)
        for seed in (41, 42):
            _fake_run(tmp_path, 'orth_r8', 'merge', d, seed, 1e-2, 0.50)
            _fake_run(tmp_path, 'add_r8', 'merge', d, seed, 1e-3, 0.40)
    rows = report.load(tmp_path)
    report.report_lr(rows)
    out = capsys.readouterr().out
    assert 'use 0.01' in out and 'EDGE' in out
    report.report_compare(rows)
    out = capsys.readouterr().out
    assert '6 paired runs' in out and 'mean +0.100' in out and 'vs add_r4: no matching' in out
