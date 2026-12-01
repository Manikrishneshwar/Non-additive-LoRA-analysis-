import json

from scripts.peak_memory import over_limit, peak_of, scan


def write_log(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(json.dumps(r) for r in rows) + '\n')


def test_peak_is_the_maximum_over_all_rows(tmp_path):
    log = tmp_path / 'a' / 'mem_log.jsonl'
    write_log(log, [{'event': 'meta'},
                    {'event': 'sample', 'max_alloc_mb': 9000, 'max_reserved_mb': 11000},
                    {'event': 'task_train_end', 'max_alloc_mb': 14000, 'max_reserved_mb': 16000},
                    {'event': 'sample', 'max_alloc_mb': 5000, 'max_reserved_mb': 6000}])
    log.write_text(log.read_text() + 'not json\n')  # a torn last line must not break it
    assert peak_of(log) == (14000, 16000)


def test_scan_lists_newest_first_and_flags_runs_over_the_limit(tmp_path):
    old, new = tmp_path / 'old' / 'mem_log.jsonl', tmp_path / 'new' / 'mem_log.jsonl'
    write_log(old, [{'max_alloc_mb': 8000, 'max_reserved_mb': 9000}])
    write_log(new, [{'max_alloc_mb': 19000, 'max_reserved_mb': 21000}])
    import os
    os.utime(old, (1, 1))
    rows = scan(tmp_path)
    assert [r['log'].split('/')[-2] for r in rows] == ['new', 'old']
    assert [r['log'].split('/')[-2] for r in over_limit(rows, 20000)] == ['new']
