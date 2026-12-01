import torch
import pytest
from adapter_ops.operators import (adapter_delta, orthogonal_delta,
  orthogonal_low_rank_core, MomentTracker, sparse_forward)
from scripts.decompose import exact_split, truncate_factors


def factors():
    torch.manual_seed(12)
    return torch.randn(5,7),torch.randn(3,7),torch.randn(5,3)


def test_additive_and_hadamard():
    w,a,b=factors()
    torch.testing.assert_close(adapter_delta(w,a,b,2,'additive'),2*(b@a))
    torch.testing.assert_close(adapter_delta(w,a,b,2,'hadamard'),2*w*(b@a))


def test_polynomial_and_gradients():
    w,a,b=factors();a.requires_grad_();b.requires_grad_()
    m=1.7*(b@a)
    val=adapter_delta(w,a,b,1.7,'polynomial',polynomial_lambda=.25)
    torch.testing.assert_close(val,m+.25*m.square())
    val.square().sum().backward()
    assert torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all()


def test_norm_preservation():
    w,a,b=factors()
    d=adapter_delta(w,a,b,.5,'norm_preserving')
    torch.testing.assert_close((w+d).norm(dim=1),w.norm(dim=1),atol=1e-5,rtol=1e-5)


def test_orthogonal_cayley():
    w,a,b=factors();p=torch.randn(3,3)*.1
    d=orthogonal_low_rank_core(a,p)
    q=torch.eye(a.shape[1])+a.T@d@a
    torch.testing.assert_close(q.T@q,torch.eye(q.shape[0]),atol=1e-5,rtol=1e-5)
    torch.testing.assert_close(orthogonal_delta(w,a,p),w@q-w,atol=1e-5,rtol=1e-5)


def test_orthogonal_identity_initialization():
    w,a,b=factors()
    torch.testing.assert_close(orthogonal_delta(w,a,torch.zeros(3,3)),torch.zeros_like(w))


def test_moment_tracking_bounded():
    w,a,b=factors();tracker=MomentTracker(a.shape[0])
    tracker.update(a,b)
    assert torch.equal(tracker.gates(),torch.ones(a.shape[0]))
    tracker.update(a*1.2,b)
    assert torch.all(tracker.gates()>0) and torch.all(tracker.gates()<=1)
    d=adapter_delta(w,a,b,1,'moment',moment_gate=tracker.gates())
    assert d.shape==w.shape


def test_sparse_selects_one_group():
    z=torch.tensor([[[1.,2.,5.,6.,0.,0.,1.,2.],[4.,3.,6.,6.,0.,0.,0.,0.]]])
    b=torch.randn(5,8)
    y,mask=sparse_forward(z,b,group_size=2,top_k=1,scale=1.)
    assert mask.shape == (1,4)
    assert mask.sum()==1
    assert mask.argmax(dim=1).item()==1
    torch.testing.assert_close(y,(z*mask.repeat_interleave(2,dim=-1).unsqueeze(1))@b.T)


def test_sparse_all_matches_dense():
    z=torch.randn(3,4,8);b=torch.randn(7,8)
    y,mask=sparse_forward(z,b,group_size=2,top_k=4,scale=.5)
    torch.testing.assert_close(y,(z@b.T)*.5)


def test_decomposition_exact():
    w,a,b=factors()
    # rank 8, split into four rank 2 groups
    torch.manual_seed(2)
    a=torch.randn(8,7);b=torch.randn(5,8)
    parts=exact_split(a,b,2)
    torch.testing.assert_close(sum(bi@ai for ai,bi in parts),b@a)


def test_svd_truncation():
    torch.manual_seed(3)
    a=torch.randn(8,10);b=torch.randn(9,8)
    aa,bb,s=truncate_factors(a,b,2)
    assert aa.shape==(2,10) and bb.shape==(9,2)
    target=b@a
    full_s=torch.linalg.svdvals(target)
    diff=torch.linalg.norm(target-bb@aa)**2
    torch.testing.assert_close(diff,(full_s[2:]**2).sum(),atol=2e-4,rtol=1e-4)


def test_invalid_sparse_rank():
    with pytest.raises(ValueError):
        sparse_forward(torch.randn(1,3,7),torch.randn(5,7),group_size=2,top_k=1,scale=1.)
