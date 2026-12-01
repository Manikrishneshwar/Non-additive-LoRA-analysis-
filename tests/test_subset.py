import json
from collections import Counter

import pytest

from scripts.make_subset import build_subset, pick_balanced, subset_dir


def write_stream(root, kind, n_tasks=6, per_task=20):
    """Tiny stand-in for an upstream task stream.

    symbol: one category per task; train_text field; train_texts is a shuffled copy.
    real:   10 sources mixed in every task; no train_text; texts index-aligned.
    """
    root.mkdir(parents=True)
    entries = [{'n_train': per_task, 'n_test': per_task} for _ in range(n_tasks)]
    manifest = {'n_tasks': n_tasks}
    manifest['tasks' if kind == 'symbol' else 'tasks_in_order'] = entries
    (root / 'manifest.json').write_text(json.dumps(manifest))
    for t in range(n_tasks):
        items, texts = [], []
        for i in range(per_task):
            if kind == 'symbol':
                items.append({'id': f't{t}_{i}', 'category': f'cat{t}', 'query': f'q{t}_{i}',
                              'answer': 'a', 'train_text': f'Question: q{t}_{i}\nAnswer: a'})
            else:
                items.append({'id': f'r{t}_{i}', 'query': f'rq{t}_{i}', 'answer': 'a',
                              'dataset': f'src{i % 10}'})
        texts = [it.get('train_text') or f"Question: {it['query']}\nAnswer: a" for it in items]
        if kind == 'symbol':
            texts = texts[::-1]  # upstream stores them shuffled
        task = root / f'task_{t}'
        task.mkdir()
        (task / 'train_items.json').write_text(json.dumps(items))
        (task / 'test_items.json').write_text(json.dumps(items))
        (task / 'train_texts.json').write_text(json.dumps(texts))


@pytest.fixture(params=['symbol', 'real'])
def stream(request, tmp_path):
    write_stream(tmp_path / 'src', request.param)
    return request.param, tmp_path / 'src'


def test_exact_counts_and_consistent_files(stream, tmp_path):
    kind, src = stream
    out = build_subset(src, tmp_path / 'out', n_tasks=5, items_per_task=6, seed=0)
    manifest = json.loads((out / 'manifest.json').read_text())
    assert manifest['n_tasks'] == 5
    for t in range(5):
        train = json.loads((out / f'task_{t}' / 'train_items.json').read_text())
        test = json.loads((out / f'task_{t}' / 'test_items.json').read_text())
        texts = json.loads((out / f'task_{t}' / 'train_texts.json').read_text())
        assert len(train) == len(test) == len(texts) == 6
        assert {i['id'] for i in train} == {i['id'] for i in test}
        assert all(any(x == f"Question: {i['query']}\nAnswer: a" for x in texts) for i in train)


def test_real_style_sources_are_balanced_across_the_stream(tmp_path):
    write_stream(tmp_path / 'src', 'real')
    out = build_subset(tmp_path / 'src', tmp_path / 'out', n_tasks=5, items_per_task=6)
    info = json.loads((out / 'subset_info.json').read_text())
    counts = info['strata_counts']
    assert sum(counts.values()) == 30 and len(counts) == 10
    assert set(counts.values()) == {3}  # 30 items over 10 sources
    for t in range(5):  # each task also gets a varied mix: >= 5 distinct sources in its 6 items
        assert len(info['composition_per_task'][str(t)]) >= 5


def test_symbol_style_is_per_task_random_and_deterministic(tmp_path):
    write_stream(tmp_path / 'src', 'symbol')
    a = build_subset(tmp_path / 'src', tmp_path / 'a', 5, 6, seed=0)
    b = build_subset(tmp_path / 'src', tmp_path / 'b', 5, 6, seed=0)
    c = build_subset(tmp_path / 'src', tmp_path / 'c', 5, 6, seed=1)
    ids = lambda d: json.loads((d / 'subset_info.json').read_text())['selected_ids']
    assert ids(a) == ids(b) and ids(a) != ids(c)
    assert all(len(v) == 6 for v in ids(a).values())


def test_idempotent_and_rejects_conflicting_parameters(tmp_path):
    write_stream(tmp_path / 'src', 'symbol')
    out = build_subset(tmp_path / 'src', tmp_path / 'out', 5, 6, seed=0)
    stamp = (out / 'subset_info.json').stat().st_mtime_ns
    assert build_subset(tmp_path / 'src', out, 5, 6, seed=0) == out
    assert (out / 'subset_info.json').stat().st_mtime_ns == stamp
    with pytest.raises(RuntimeError):
        build_subset(tmp_path / 'src', out, 5, 7, seed=0)


def test_rejects_too_many_items_or_tasks(tmp_path):
    write_stream(tmp_path / 'src', 'symbol', n_tasks=3, per_task=5)
    with pytest.raises(ValueError):
        build_subset(tmp_path / 'src', tmp_path / 'x', 3, 6)
    with pytest.raises(ValueError):
        build_subset(tmp_path / 'src', tmp_path / 'y', 4, 2)


def test_pick_balanced_prefers_least_used_stratum():
    import random
    items = [{'dataset': 'a'}] * 4 + [{'dataset': 'b'}] * 4
    taken = Counter({'a': 5})  # 'a' already over-used elsewhere in the stream
    picks = pick_balanced(items, 3, random.Random(0), taken)
    assert [items[i]['dataset'] for i in picks] == ['b', 'b', 'b']


def test_task_offset_reads_later_tasks_and_gets_its_own_directory(tmp_path):
    write_stream(tmp_path / 'src', 'symbol', n_tasks=8)
    out = build_subset(tmp_path / 'src', tmp_path / 'dev', 3, 4, seed=0, task_offset=5)
    info = json.loads((out / 'subset_info.json').read_text())
    ids = [i for v in info['selected_ids'].values() for i in v]
    assert ids and all(i.startswith(('t5_', 't6_', 't7_')) for i in ids)  # disk tasks 5 to 7
    assert info['task_offset'] == 5
    assert json.loads((out / 'manifest.json').read_text())['n_tasks'] == 3
    assert len(list(out.glob('task_*'))) == 3  # renumbered 0..2 for upstream
    with pytest.raises(ValueError):
        build_subset(tmp_path / 'src', tmp_path / 'bad', 4, 4, task_offset=5)  # 5 + 4 > 8
    assert subset_dir('symbol_qa', 5, 6, 0, tmp_path, task_offset=50).name == 'symbol_qa_T5_n6_s0_o50'
    assert subset_dir('symbol_qa', 5, 6, 0, tmp_path).name == 'symbol_qa_T5_n6_s0'  # unchanged


def test_subset_dir_name_encodes_every_parameter(tmp_path):
    assert subset_dir('real_qa', 5, 6, 0, tmp_path).name == 'real_qa_T5_n6_s0'
