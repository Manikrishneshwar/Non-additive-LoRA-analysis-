"""Imported automatically by Python when ortho/hooks/ is first on PYTHONPATH.

ortho/run.py sets ORTHO_BRIDGE=1 for orthogonal training only; evaluation loads merged
checkpoints (plain models) and needs no bridge. Only one sitecustomize is ever imported,
so the shared hooks/ bridge stays off in these processes.
"""
import os

if os.environ.get('ORTHO_BRIDGE') == '1':
    from ortho.bridge import install
    install()
