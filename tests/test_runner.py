from pathlib import Path
from types import SimpleNamespace
import pytest
from scripts.run_experiment import validate, DATASET_PATHS, TARGETS


def a(**overrides):
    d=dict(rank=8,n_tasks=10,epochs=2,operator='additive',group_size=2,top_k=1)
    d.update(overrides)
    return SimpleNamespace(**d)


def test_sparse_incompatible_merge():
    with pytest.raises(ValueError,match='cannot be statically merged'):
        validate(a(operator='sparse'),['--merge_lora_per_task'])


def test_moment_requires_merge():
    with pytest.raises(ValueError,match='requires a merged'):
        validate(a(operator='moment'),[])


def test_valid_methods():
    validate(a(operator='sparse'),[])
    validate(a(operator='orthogonal'),['--merge_lora_per_task'])


def test_operator_guards():
    with pytest.raises(ValueError):
        validate(a(operator='sparse',rank=7),[])


# --- moment-gate settings ------------------------------------------------------

from scripts.run_experiment import DEFAULT_LR, operator_env, run_key  # noqa: E402

MERGE = ['--merge_lora_per_task']


def moment_args(**overrides):
    d = dict(dataset='symbol_qa', method='merge', operator='moment', rank=8, placement='all',
             lr=DEFAULT_LR, seed=41, n_tasks=5, items_per_task=6, epochs=10, group_size=1,
             top_k=1, moment_beta=0.95, moment_penalty=0.5, moment_floor=0.05,
             moment_normalize=False)
    d.update(overrides)
    return SimpleNamespace(**d)


def test_moment_settings_only_apply_to_moment():
    with pytest.raises(ValueError, match='only apply to the moment operator'):
        validate(moment_args(operator='additive', moment_normalize=True), MERGE)
    validate(moment_args(operator='additive'), MERGE)  # defaults are fine for any operator


@pytest.mark.parametrize('bad', [dict(moment_beta=1.0), dict(moment_penalty=-1.0),
                                 dict(moment_floor=0.0), dict(moment_floor=2.0)])
def test_moment_bad_settings_rejected(bad):
    with pytest.raises(ValueError):
        validate(moment_args(**bad), MERGE)


def test_spec_moment_run_has_no_gate_suffix():
    key = run_key(moment_args())
    assert key == 'symbol_qa/merge/moment/r8_all_T5_n6/seed_41'


def test_moment_ablations_get_their_own_directories():
    keys = {run_key(moment_args(**o)) for o in
            (dict(), dict(moment_normalize=True), dict(moment_beta=0.9),
             dict(moment_penalty=1.0), dict(moment_floor=0.1))}
    assert len(keys) == 5
    assert run_key(moment_args(moment_normalize=True, moment_beta=0.9)).endswith(
        'r8_all_T5_n6_mb0.9_mnorm/seed_41')


def test_moment_env_reaches_the_bridge(tmp_path):
    env = operator_env(moment_args(moment_normalize=True, moment_floor=0.1), tmp_path)
    assert env == {'COMPOSE_MOMENT_BETA': '0.95', 'COMPOSE_MOMENT_PENALTY': '0.5',
                   'COMPOSE_MOMENT_FLOOR': '0.1', 'COMPOSE_MOMENT_NORMALIZE': '1',
                   'COMPOSE_STATS_DIR': str(tmp_path / 'checkpoints')}
    assert operator_env(moment_args(operator='additive'), tmp_path) == {}


# --- micro-batch (gradient accumulation) ----------------------------------------

import sys  # noqa: E402

from scripts.run_experiment import commands, parser  # noqa: E402


@pytest.mark.parametrize('micro', [1, 2, 4, 8])
def test_micro_batch_must_divide_the_paper_batch(micro):
    validate(moment_args(micro_batch=micro), MERGE)


@pytest.mark.parametrize('micro', [0, 3, 16])
def test_bad_micro_batch_rejected(micro):
    with pytest.raises(ValueError, match='micro-batch'):
        validate(moment_args(micro_batch=micro), MERGE)


def test_micro_batch_runs_get_their_own_directory_and_default_runs_do_not_move():
    assert run_key(moment_args(micro_batch=8)) == run_key(moment_args())  # unchanged paths
    assert run_key(moment_args(micro_batch=4)).endswith('r8_all_T5_n6_ub4/seed_41')
    assert run_key(moment_args(micro_batch=4, lr=1e-3)).endswith('_ub4_lr0.001/seed_41')


def _fake_upstream(tmp_path, monkeypatch):
    """A stand-in for third_party/compose-cl that only provides the method registry."""
    up = tmp_path / 'upstream'
    (up / 'experiments').mkdir(parents=True)
    (up / 'experiments' / '__init__.py').write_text('')
    (up / 'experiments' / 'methods.py').write_text(
        "def paper_methods(dataset):\n"
        "    return {'merge': ['--merge_lora_per_task'],\n"
        "            'si_sd_replay_merge': ['--SI', '--merge_lora_per_task']}\n")
    for name in ('experiments', 'experiments.methods'):
        monkeypatch.delitem(sys.modules, name, raising=False)
    return up


def _train_flag(train, flag):
    return train[train.index(flag) + 1]


def test_micro_batch_becomes_batch_size_and_grad_accum(tmp_path, monkeypatch):
    up = _fake_upstream(tmp_path, monkeypatch)
    base = ['--method', 'si_sd_replay_merge', '--operator', 'moment', '--rank', '8',
            '--upstream', str(up), '--output-root', str(tmp_path / 'runs')]
    train, _, out, meta = commands(parser().parse_args(base), up)
    assert (_train_flag(train, '--batch_size'), _train_flag(train, '--grad_accum')) == ('8', '1')
    assert meta['micro_batch'] == 8 and meta['grad_accum'] == 1
    monkeypatch.delitem(sys.modules, 'experiments.methods', raising=False)
    monkeypatch.delitem(sys.modules, 'experiments', raising=False)
    train, _, out4, meta = commands(parser().parse_args(base + ['--micro-batch', '4']), up)
    assert (_train_flag(train, '--batch_size'), _train_flag(train, '--grad_accum')) == ('4', '2')
    assert meta['micro_batch'] == 4 and meta['grad_accum'] == 2
    assert out4 != out and out4.parent.name.endswith('_ub4')
