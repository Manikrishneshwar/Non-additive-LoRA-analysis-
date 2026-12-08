"""scripts/route_audit.py: balance of group usage, cross-task overlap, and which runs are read."""
import importlib.util
import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('route_audit', ROOT / 'scripts' / 'route_audit.py')
ra = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ra)


def payload(counts_by_module, g=2, k=1, tokens=1000):
    return {'group_size': g, 'top_k': k,
            'modules': {name: {'counts': c, 'tokens': tokens} for name, c in counts_by_module.items()}}


def write_run(root, name, per_task, g=2, k=1, final=0.5, items=None, offset=0, method='si_sd_replay', seed=41,
              balance=0.0):
    d = root / name
    (d / 'results' / f'seed_{seed}').mkdir(parents=True)
    (d / 'manifest.json').write_text(json.dumps(dict(
        dataset='llm_qa', method=method, operator='sparse', rank=8, seed=seed, lr=1e-3, group_size=g, top_k=k,
        items_per_task=items, task_offset=offset, n_tasks=5, **({'route_balance': balance} if balance else {}))))
    (d / 'results' / f'seed_{seed}' / 'results.json').write_text(json.dumps({'avg_final_accuracy': final}))
    for t, counts in enumerate(per_task):
        c = d / 'checkpoints' / f'seed_{seed}' / f'after_task_{t}'
        c.mkdir(parents=True)
        (c / 'route_stats.json').write_text(json.dumps(payload(
            {f'base_model.model.model.layers.{i}.self_attn.q_proj': counts for i in range(3)}, g, k)))


def test_even_usage_has_entropy_one_and_uses_the_whole_stored_rank():
    s = ra.module_stats([250, 250, 250, 250], 1000)
    assert s['h_norm'] == pytest.approx(1.0) and s['eff_groups'] == pytest.approx(4.0)
    assert s['dead'] == 0 and s['always'] == 0 and s['max_freq'] == pytest.approx(0.25)


def test_one_group_taking_everything_is_collapsed():
    s = ra.module_stats([1000, 0, 0, 0], 1000)
    assert s['h_norm'] == 0 and s['eff_groups'] == pytest.approx(1.0)
    assert s['dead'] == 3 and s['always'] == 1


def test_stored_rank_used_is_group_size_times_effective_groups():
    row, _ = ra.task_summary(payload({'base_model.model.model.layers.0.self_attn.q_proj': [500, 500, 0, 0]}, g=2))
    assert row['eff_groups'] == pytest.approx(2.0) and row['stored_rank_used'] == pytest.approx(4.0)
    assert row['frac_dead'] == 1.0 and row['h_norm'] == pytest.approx(math.log(2) / math.log(4))


def test_overlap_is_one_for_the_same_usage_and_zero_for_disjoint_groups():
    a = {'m': [0.5, 0.5, 0.0, 0.0]}
    assert ra.overlap(a, a) == (pytest.approx(1.0), 1.0)
    cos, agree = ra.overlap(a, {'m': [0.0, 0.0, 0.5, 0.5]})
    assert cos == pytest.approx(0.0) and agree == 0.0


def test_runs_are_read_per_scale_and_dev_runs_are_left_out(tmp_path):
    even = [[250, 250, 250, 250]] * 5
    write_run(tmp_path, 'mid', even, items=None)
    write_run(tmp_path, 'tiny', even, items=6, seed=42)
    write_run(tmp_path, 'dev', even, items=None, offset=50, seed=43)
    runs = ra.load_runs([tmp_path])
    assert sorted(r['scale'] for r in runs) == ['mid', 'tiny'] and all(len(r['tasks']) == 5 for r in runs)


def test_first_root_wins_a_cell_and_cross_task_overlap_tracks_the_usage(tmp_path):
    a, b = tmp_path / 'a', tmp_path / 'b'
    same = [[700, 100, 100, 100]] * 5
    shifting = [[700, 100, 100, 100], [100, 700, 100, 100], [100, 100, 700, 100], [100, 100, 100, 700],
                [700, 100, 100, 100]]
    write_run(a, 'x', same)
    write_run(b, 'x', shifting)
    (run,) = ra.load_runs([a, b])
    assert run['cos_next'] == pytest.approx(1.0) and run['top_agree_next'] == 1.0
    write_run(tmp_path / 'c', 'y', shifting)
    (run,) = ra.load_runs([tmp_path / 'c'])
    assert run['cos_next'] < 0.5 and run['top_agree_next'] == 0.0


def test_report_has_all_five_sections_and_names_the_arm(tmp_path):
    write_run(tmp_path, 'm', [[400, 300, 200, 100]] * 5, final=0.6)
    text = ra.report(ra.load_runs([tmp_path]))
    for section in ('## A.', '## B.', '## C.', '## D.', '## E.'):
        assert section in text
    assert 'mid, si_sd_replay, g=2 top-1, lr 1e-3' in text and '60.0' in text
    assert '|' not in ra.arm_label(('mid', 'si_sd_replay', 2, 1, 1e-3, 0.0))


def test_parity_runs_that_activate_every_group_are_not_audited(tmp_path):
    even = [[250, 250, 250, 250]] * 5
    write_run(tmp_path, 'routed', even, g=2, k=1, seed=41)
    write_run(tmp_path, 'all_groups', even, g=2, k=4, seed=42)      # 4 groups, all active
    write_run(tmp_path, 'one_group', [[1000]] * 5, g=8, k=1, seed=43)
    assert [(r['g'], r['k']) for r in ra.load_runs([tmp_path])] == [(2, 1)]


def test_a_balanced_router_is_its_own_arm_and_never_replaces_the_plain_one(tmp_path):
    write_run(tmp_path, 'plain', [[700, 100, 100, 100]] * 5, final=0.5)
    write_run(tmp_path, 'bal', [[250, 250, 250, 250]] * 5, final=0.6, balance=0.002)   # same cell otherwise
    runs = ra.load_runs([tmp_path])
    assert sorted(r['balance'] for r in runs) == [0.0, 0.002]
    labels = [ra.arm_label(k) for k in ra.summarize(runs)]
    assert any('balanced 0.002' in l for l in labels) and any('balanced' not in l for l in labels)


def test_arm_label_keeps_the_2p5e_minus_4_rate():
    assert ra.arm_label(('mid', 'vanilla', 1, 1, 2.5e-4, 0.002)).endswith('balanced 0.002, lr 2.5e-4')
    assert ra.arm_label(('mid', 'vanilla', 1, 1, 5e-4, 0.0)).endswith('lr 5e-4')
