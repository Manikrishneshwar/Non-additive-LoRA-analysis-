"""The Skipjack queue runner (slurm/run_queue_skipjack.sbatch), driven with a fake run script."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'slurm' / 'run_queue_skipjack.sbatch'
pytestmark = pytest.mark.skipif(shutil.which('bash') is None, reason='needs bash')

FAKE_RUN = """#!/bin/bash
cat > /dev/null   # a run that reads stdin must not eat the rest of the queue
echo "ran ${NAME}" >> "${LOG}"
[[ "${NAME}" == bad ]] && exit 1
mkdir -p "${OUTPUT_ROOT}/${NAME}/results/seed_41"
echo '{}' > "${OUTPUT_ROOT}/${NAME}/results/seed_41/results.json"
"""


def run_queue(tmp_path, names, extra_env=None, path_prefix=None):
    runner = tmp_path / 'fake_run.sh'
    runner.write_text(FAKE_RUN)
    queue = tmp_path / 'queue.txt'
    queue.write_text(''.join(f'{n}|{n}/results/seed_41/results.json|NAME={n}\n' for n in names))
    env = {k: v for k, v in os.environ.items() if not k.startswith('SLURM_')}
    env.update(QUEUE_RUNNER=str(runner), OUTPUT_ROOT=str(tmp_path / 'runs'),
               LOG=str(tmp_path / 'log.txt'), SLURM_SUBMIT_DIR=str(tmp_path))
    if path_prefix:
        env['PATH'] = f'{path_prefix}{os.pathsep}{env["PATH"]}'
    env.update(extra_env or {})
    out = subprocess.run(['bash', str(SCRIPT), str(queue)], env=env, capture_output=True,
                         text=True, timeout=60)
    log = (tmp_path / 'log.txt').read_text().split('\n')[:-1] if (tmp_path / 'log.txt').exists() else []
    return out, log


def test_runs_every_pending_entry_in_order_and_continues_after_a_failure(tmp_path):
    out, log = run_queue(tmp_path, ['a', 'bad', 'b', 'c'])
    assert out.returncode == 0, out.stderr
    assert log == ['ran a', 'ran bad', 'ran b', 'ran c']
    assert '3 ran, 1 failed, 0 already done' in out.stdout
    assert 'resubmit to continue' in out.stdout


def test_resubmitting_skips_finished_runs(tmp_path):
    run_queue(tmp_path, ['a', 'b'])
    out, log = run_queue(tmp_path, ['a', 'b', 'c'])
    assert log == ['ran a', 'ran b', 'ran c']  # a and b ran once, in the first job
    assert '1 ran, 0 failed, 2 already done' in out.stdout
    assert 'every run in the queue is done' in out.stdout


def fake_squeue(tmp_path, time_left):
    bindir = tmp_path / 'bin'
    bindir.mkdir()
    (bindir / 'squeue').write_text(f'#!/bin/bash\necho "{time_left}"\n')
    (bindir / 'squeue').chmod(0o755)
    return str(bindir)


@pytest.mark.parametrize('time_left,reserve,starts', [
    ('1-02:03:04', '1500', True),    # 1563 min left
    ('1-02:03:04', '1600', False),
    ('35:00', '40', False),          # MM:SS
    ('3:59:10', '40', True),         # H:MM:SS
])
def test_no_run_starts_too_close_to_the_time_limit(tmp_path, time_left, reserve, starts):
    out, log = run_queue(tmp_path, ['a'], extra_env={'SLURM_JOB_ID': '1', 'QUEUE_RESERVE_MIN': reserve},
                         path_prefix=fake_squeue(tmp_path, time_left))
    assert out.returncode == 0, out.stderr
    assert (log == ['ran a']) == starts
    if not starts:
        assert '1 left for the next job' in out.stdout
