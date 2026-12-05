"""--drop-merged-models: remove scored merged-run models, keep logs, refuse an unscored run."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    'run_experiment', Path(__file__).resolve().parents[1] / 'scripts' / 'run_experiment.py')
rx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rx)


def make_run(tmp_path, scored):
    ck = tmp_path / 'checkpoints' / 'seed_41'
    for t in (3, 4):
        (ck / f'after_task_{t}').mkdir(parents=True)
        (ck / f'after_task_{t}' / 'model.safetensors').write_text('x')
    (ck / 'mem_log.jsonl').write_text('{}')
    if scored:
        res = tmp_path / 'results' / 'seed_41'
        res.mkdir(parents=True)
        (res / 'results.json').write_text('{}')
    return ck


def test_models_dropped_logs_kept(tmp_path):
    ck = make_run(tmp_path, scored=True)
    rx.drop_merged_models(tmp_path, 41)
    assert not list(ck.glob('after_task_*'))
    assert (ck / 'mem_log.jsonl').is_file()
    assert (tmp_path / 'results' / 'seed_41' / 'results.json').is_file()


def test_unscored_run_keeps_models(tmp_path):
    ck = make_run(tmp_path, scored=False)
    with pytest.raises(SystemExit):
        rx.drop_merged_models(tmp_path, 41)
    assert len(list(ck.glob('after_task_*'))) == 2
