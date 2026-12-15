"""Geometry diagnostics for one merged orthogonal update (pure torch, no PEFT).

The operator is W' = W Q with Q = I + A^T D A (adapter_ops.operators.orthogonal_low_rank_core).
Every quantity below is computed from r x r matrices except the row norms, so it is cheap
at merge time even for the largest projections:

  ||Q - I||_F^2       = tr(D^T G D G),            G = A A^T
  ||Q^T Q - I||_F^2   = tr(E^T G E G),            E = D + D^T + D^T G D

rotation_fro    how far the task rotated the input space of this matrix (0 = no change)
orth_error      how far Q is from orthogonal in exact fp32 arithmetic (should be ~1e-6)
delta_rel       ||W' - W||_F / ||W||_F, the relative size of the merged update
rownorm_drift   |row norm after / row norm before - 1| of the bf16 weights actually merged.
                W Q keeps every row norm of W in exact arithmetic (this is the "geometry
                preserving" property of H2); what remains is bf16 rounding.
"""
from __future__ import annotations

import math

import torch

from adapter_ops.operators import orthogonal_low_rank_core


@torch.no_grad()
def cayley_stats(W: torch.Tensor, A: torch.Tensor, P: torch.Tensor,
                 delta: torch.Tensor) -> dict:
    a = A.float()
    p = P.float()
    G = a @ a.T
    D = orthogonal_low_rank_core(a, p)
    rot_sq = torch.trace(D.T @ G @ D @ G).clamp_min(0)
    E = D + D.T + D.T @ G @ D
    orth_sq = torch.trace(E.T @ G @ E @ G).abs()
    w = W.float()
    merged = (W + delta.to(W.dtype)).float()  # exactly what PEFT writes into the base weight
    before = w.norm(dim=1).clamp_min(1e-12)
    drift = (merged.norm(dim=1) / before - 1).abs()
    return {
        'rotation_fro': math.sqrt(rot_sq.item()),
        'orth_error': math.sqrt(orth_sq.item()),
        'skew_fro': (p - p.T).norm().item(),
        'a_fro': a.norm().item(),
        'delta_rel': (delta.float().norm() / w.norm().clamp_min(1e-12)).item(),
        'rownorm_drift_max': drift.max().item(),
        'rownorm_drift_mean': drift.mean().item(),
    }


SUMMARY_KEYS = ('rotation_fro', 'orth_error', 'delta_rel', 'rownorm_drift_max')


def summarize(modules: dict) -> dict:
    """Mean and max over modules of the main statistics."""
    out = {'n_modules': len(modules)}
    for key in SUMMARY_KEYS:
        values = [m[key] for m in modules.values() if key in m]
        if values:
            out[key + '_mean'] = sum(values) / len(values)
            out[key + '_max'] = max(values)
    return out
