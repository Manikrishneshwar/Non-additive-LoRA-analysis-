"""Pure PyTorch algebra for LoRA update operators.

All variants operate on a frozen base W (out,in), A (rank,in), B (out,rank).
The returned effective delta is added to W.  Functions are intentionally kept
independent of PEFT to permit unit tests without transformer dependencies.
"""
from __future__ import annotations
import torch

SUPPORTED = (
    "additive", "hadamard", "polynomial", "orthogonal", "moment", "sparse", "norm_preserving"
)


def adapter_delta(base: torch.Tensor, A: torch.Tensor, B: torch.Tensor,
                  scale: float, operator: str, *, polynomial_lambda: float = 0.25,
                  moment_gate: torch.Tensor | None = None) -> torch.Tensor:
    """Dense deltas for weight-space operators; do not use for sparse routing."""
    if operator not in SUPPORTED:
        raise ValueError(operator)
    raw = B @ A
    if operator == "additive":
        return scale * raw
    if operator == "hadamard":
        return scale * base * raw
    if operator == "polynomial":
        m = scale * raw
        return m + polynomial_lambda * m.square()
    if operator == "moment":
        if moment_gate is None or moment_gate.shape != (A.shape[0],):
            raise ValueError("moment requires rank-wise gate")
        return scale * ((B * moment_gate.unsqueeze(0)) @ A)
    if operator == "norm_preserving":
        m = scale * raw
        w_new = base + m
        norm_before = base.float().norm(dim=1, keepdim=True).clamp_min(1e-8)
        norm_after = w_new.float().norm(dim=1, keepdim=True).clamp_min(1e-8)
        return (w_new.float() * (norm_before / norm_after) - base.float()).to(base.dtype)
    raise ValueError(f"{operator}: needs orthogonal_delta or sparse_forward")


def orthogonal_low_rank_core(A: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
    """Return D s.t. Q=I+A.T @ D @ A is an orthogonal Cayley transform.

    S=A.T@(P-P.T)@A, Q=(I-S)(I+S)^-1.
    Q-I=-2 A.T [I+(P-P.T) A A.T]^-1 (P-P.T) A.
    Uses an r x r solve, not an n x n inverse. Float32 for stability.
    """
    a = A.float()
    p = P.float()
    k = p - p.T
    eye = torch.eye(k.shape[0], device=k.device, dtype=k.dtype)
    return -2.0 * torch.linalg.solve(eye + k @ (a @ a.T), k)


def orthogonal_delta(base: torch.Tensor, A: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
    a = A.float()
    d = orthogonal_low_rank_core(a, P)
    return (((base.float() @ a.T) @ d) @ a).to(base.dtype)


def sparse_forward(z: torch.Tensor, B: torch.Tensor, *, group_size: int,
                   top_k: int, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Route rank groups by activation magnitude, fixed per sequence.

    z = input @ A.T, shape (batch,time,rank) or (batch,rank).
    Returns adapter contribution and binary (batch,n_groups) mask.  The router
    is an inexpensive *heuristic* baseline, not a learned reward router.
    """
    if z.ndim not in (2, 3):
        raise ValueError("expected 2D or 3D activation")
    rank = z.shape[-1]
    if rank % group_size:
        raise ValueError("rank must be divisible by group_size")
    n = rank // group_size
    if not 1 <= top_k <= n:
        raise ValueError("top_k out of range")
    grouped = z.reshape(*z.shape[:-1], n, group_size)
    if z.ndim == 3:
        scores = grouped.detach().square().sum(-1).mean(1)  # (batch,n)
    else:
        scores = grouped.detach().square().sum(-1)
    chosen = scores.topk(top_k, dim=-1).indices
    mask = torch.zeros_like(scores).scatter_(1, chosen, 1.0)
    rank_mask = mask.repeat_interleave(group_size, dim=-1)
    if z.ndim == 3:
        rank_mask = rank_mask.unsqueeze(1)
    return (z * rank_mask) @ B.T * scale, mask


class MomentTracker:
    """Per-rank EMA of component strength and dispersion. Experimental heuristic.

    Keeps bounded gates and does NOT track optimizer gradients. It updates once
    whenever explicitly called. Training integration must call this in no_grad.
    """
    def __init__(self, rank: int, *, beta: float = 0.95, penalty: float = 0.5,
                 device=None):
        self.mean = torch.zeros(rank, device=device)
        self.var = torch.zeros(rank, device=device)
        self.beta = beta
        self.penalty = penalty
        self.count = 0

    @torch.no_grad()
    def update(self, A: torch.Tensor, B: torch.Tensor):
        s = A.float().norm(dim=1) * B.float().norm(dim=0)
        s = s.to(self.mean.device)
        if self.count == 0:
            self.mean.copy_(s)
            self.var.zero_()
        else:
            difference = s - self.mean
            self.mean.mul_(self.beta).add_(s * (1-self.beta))
            self.var.mul_(self.beta).add_((1-self.beta)*difference.square())
        self.count += 1

    def gates(self) -> torch.Tensor:
        rel = self.var.clamp_min(0).sqrt() / self.mean.abs().clamp_min(1e-6)
        return (1 / (1+self.penalty * rel)).clamp(0.05, 1.0)
