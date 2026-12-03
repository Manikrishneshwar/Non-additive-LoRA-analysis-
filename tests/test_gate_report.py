import json

from scripts.gate_report import collect, summarize


def record(index, gates_by_module, count=10, floor=0.05, normalize=False):
    return {'merge_index': index, 'beta': 0.95, 'penalty': 0.5, 'floor': floor,
            'normalize': normalize,
            'modules': {name: {'gates': g, 'strength_mean': [0.0] * len(g),
                               'strength_std': [0.0] * len(g), 'count': count}
                        for name, g in gates_by_module.items()}}


def test_summary_of_one_task():
    row = summarize(record(0, {'q': [1.0, 1.0], 'v': [0.05, 0.45]}))
    assert row['modules'] == 2 and row['updates'] == 10
    assert abs(row['mean_gate'] - 0.625) < 1e-9
    assert row['min_gate'] == 0.05 and row['max_gate'] == 1.0
    assert abs(row['mean_gate_spread'] - 0.1) < 1e-9  # q: 0, v: 0.2 -> mean 0.1
    assert row['frac_at_floor'] == 0.25


def test_normalized_gates_have_no_floor_share():
    assert summarize(record(0, {'q': [0.5, 1.5]}, normalize=True))['frac_at_floor'] is None


def test_collect_orders_tasks(tmp_path):
    path = tmp_path / 'checkpoints' / 'gate_stats.jsonl'
    path.parent.mkdir()
    path.write_text('\n'.join(json.dumps(record(i, {'q': [1.0, 0.5]})) for i in (1, 0)) + '\n')
    assert [row['task'] for row in collect(tmp_path)] == [0, 1]
