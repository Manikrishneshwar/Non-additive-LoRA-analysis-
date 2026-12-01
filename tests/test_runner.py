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
