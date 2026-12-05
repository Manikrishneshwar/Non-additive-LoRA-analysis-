"""The work list that feeds slurm/worker.sbatch: parsing submit lines and ordering."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    'make_worklist', Path(__file__).resolve().parents[1] / 'scripts' / 'make_worklist.py')
mw = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mw)


def line(name, **env):
    e = ','.join(f'{k}={v}' for k, v in env.items())
    return f'sbatch -J {name} --time=01:00:00 --export=ALL,{e} slurm/run_operator.sbatch'


def test_parse_recovers_name_and_settings():
    name, pairs = mw.parse_submit_line(line('sym-add_r8-vanilla-s41', DATASET='symbol_qa',
                                            MODEL='Qwen/Qwen3-1.7B-Base', LR='0.001'))
    assert name == 'sym-add_r8-vanilla-s41'
    assert dict(pairs) == {'DATASET': 'symbol_qa', 'MODEL': 'Qwen/Qwen3-1.7B-Base', 'LR': '0.001'}


def test_other_jobs_are_ignored():
    assert mw.parse_submit_line('sbatch -p gpu -w c05 --wrap=true') is None
    assert mw.parse_submit_line('sbatch -J probe slurm/gpu_probe.sbatch') is None


def test_order_is_core_then_lr_sweep_then_merged_vanilla_first():
    jobs = [
        ('1', line('merged', METHOD='si_sd_replay_merge', SEED='41', DATASET='d')),
        ('2', line('sweep', METHOD='vanilla', SEED='41', DATASET='d', TASK_OFFSET='50')),
        ('3', line('anchored-s42', METHOD='si_sd_replay', SEED='42', DATASET='d')),
        ('4', line('anchored-s41', METHOD='si_sd_replay', SEED='41', DATASET='d')),
        ('5', line('vanilla-s42', METHOD='vanilla', SEED='42', DATASET='d')),
    ]
    rows = mw.build(jobs)
    assert [r.split('|')[2] for r in rows] == [
        'vanilla-s42', 'anchored-s41', 'anchored-s42', 'sweep', 'merged']
    assert rows[0].startswith('001|5|vanilla-s42|METHOD=vanilla')  # index|queued job id|name|env
