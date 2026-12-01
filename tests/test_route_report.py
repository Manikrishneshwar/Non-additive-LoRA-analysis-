import json

import pytest

from scripts.route_report import collect, normalized_entropy, summarize


def test_entropy_extremes():
    assert normalized_entropy([10, 10, 10, 10]) == pytest.approx(1.0)
    assert normalized_entropy([40, 0, 0, 0]) == pytest.approx(0.0)
    assert 0.0 < normalized_entropy([30, 5, 3, 2]) < 1.0


def test_summary_flags_dominated_modules():
    payload = {'modules': {
        'balanced': {'counts': [10, 10, 10, 10], 'tokens': 40},
        'collapsed': {'counts': [40, 0, 0, 0], 'tokens': 40},
    }}
    s = summarize(payload)
    assert s['modules'] == 2
    assert s['frac_modules_max_share_gt_half'] == pytest.approx(0.5)
    assert s['min_norm_entropy'] == pytest.approx(0.0)
    assert s['mean_norm_entropy'] == pytest.approx(0.5)


def test_collect_orders_tasks_numerically(tmp_path):
    for t in (2, 10, 1):
        d = tmp_path / 'checkpoints' / 'seed_41' / f'after_task_{t}'
        d.mkdir(parents=True)
        (d / 'route_stats.json').write_text(json.dumps(
            {'modules': {'m': {'counts': [1, 1, 1, 1], 'tokens': 4}}}))
    assert [r['task'] for r in collect(tmp_path)] == [1, 2, 10]
