#!/usr/bin/env python3
"""Exact rank grouping and compact SVD truncation for an adapter's factors.

Use as a library; does not need a model checkpoint or construct a dense update.
"""
import torch


def exact_split(A: torch.Tensor, B: torch.Tensor, group_size: int = 2):
    r=A.shape[0]
    if r != B.shape[1] or r % group_size:
        raise ValueError('incompatible factors or group size')
    return [(A[i:i+group_size,:],B[:,i:i+group_size])
            for i in range(0,r,group_size)]


def truncate_factors(A: torch.Tensor, B: torch.Tensor, target_rank: int):
    """Optimal rank-k approximation using QR+small SVD, no large BA matrix."""
    if not 1 <= target_rank <= min(A.shape[0],B.shape[1]):
        raise ValueError('rank out of range')
    qb,rb=torch.linalg.qr(B.float(),mode='reduced')
    qa,ra=torch.linalg.qr(A.float().T,mode='reduced')
    u,s,vh=torch.linalg.svd(rb@ra.T,full_matrices=False)
    k=target_rank
    root=s[:k].sqrt()
    Bsmall=(qb@u[:,:k])*root.unsqueeze(0)
    Asmall=root.unsqueeze(1)*(vh[:k,:]@qa.T)
    return Asmall.to(A.dtype),Bsmall.to(B.dtype),s
