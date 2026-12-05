"""scripts/parity_check.py: identical passes, a metric change fails, answer noise needs a tolerance."""
import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    'parity_check', Path(__file__).resolve().parents[1] / 'scripts' / 'parity_check.py')
pc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pc)


def result(generated=('a', 'b', 'c', 'd'), acc=0.5):
    return {'accuracy_matrix': [[acc]], 'avg_final_accuracy': acc, 'total_train_time_sec': 1.0,
            'detail_log': [{'results': [{'generated': g} for g in generated]}]}


def write(tmp_path, name, obj):
    path = tmp_path / name
    path.write_text(json.dumps(obj))
    return str(path)


def test_identical_ignoring_wall_clock(tmp_path):
    a, b = result(), result()
    b['total_train_time_sec'] = 99.0
    assert pc.main(write(tmp_path, 'a', a), write(tmp_path, 'b', b)) == 0


def test_metric_change_fails_even_with_tolerance(tmp_path):
    assert pc.main(write(tmp_path, 'a', result()), write(tmp_path, 'b', result(acc=0.6)),
                   tolerate=0.5) == 1


def test_answer_noise_needs_a_tolerance(tmp_path):
    a, b = write(tmp_path, 'a', result()), write(tmp_path, 'b', result(('a', 'b', 'c', 'X')))
    assert pc.main(a, b) == 1                       # strict: one of four answers differs
    assert pc.main(a, b, tolerate=0.25) == 0
    assert pc.main(a, b, tolerate=0.20) == 1
