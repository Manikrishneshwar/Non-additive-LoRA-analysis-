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


# ---- balanced sparse router ---------------------------------------------------------------
def sparse_args(**overrides):
    d = dict(dataset='symbol_qa', method='si_sd_replay', operator='sparse', rank=8, placement='all',
             lr=DEFAULT_LR, seed=41, n_tasks=5, items_per_task=None, epochs=10, group_size=2, top_k=1,
             route_balance=0.0)
    d.update(overrides)
    return SimpleNamespace(**d)


def test_the_plain_sparse_router_keeps_its_directory_and_manifest_unchanged():
    assert run_key(sparse_args()) == 'symbol_qa/si_sd_replay/sparse/r8_all_T5_g2k1/seed_41'
    assert run_key(sparse_args(route_balance=0.002)) == 'symbol_qa/si_sd_replay/sparse/r8_all_T5_g2k1_bal0.002/seed_41'


def test_balancing_reaches_the_bridge_for_sparse_only_and_is_always_set_for_sparse(tmp_path):
    assert operator_env(sparse_args(route_balance=0.002), tmp_path) == {'COMPOSE_ROUTE_BALANCE': '0.002'}
    assert operator_env(sparse_args(), tmp_path) == {'COMPOSE_ROUTE_BALANCE': '0'}   # explicit off
    assert operator_env(moment_args(operator='additive'), tmp_path) == {}


@pytest.mark.parametrize('bad', [dict(operator='additive', route_balance=0.002), dict(route_balance=0.5),
                                 dict(route_balance=-0.01)])
def test_bad_balancing_settings_are_rejected(bad):
    with pytest.raises(ValueError):
        validate(sparse_args(**bad), ['--merge_lora_per_task'] if bad.get('operator') == 'additive' else [])
