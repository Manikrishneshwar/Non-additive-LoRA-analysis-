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


def test_sparse_selects_one_group_per_token():
    # token 0 -> group 1 (norm^2 61); token 1 -> group 0 (norm^2 72)
    z=torch.tensor([[[1.,2.,5.,6.,0.,0.,1.,2.],[6.,6.,2.,1.,0.,0.,0.,0.]]])
    b=torch.randn(5,8)
    y,mask=sparse_forward(z,b,group_size=2,top_k=1,scale=1.)
    assert mask.shape == (1,2,4)
    assert torch.equal(mask.sum(-1),torch.ones(1,2))
    assert mask.argmax(dim=-1).tolist()==[[1,0]]
    torch.testing.assert_close(y,(z*mask.repeat_interleave(2,dim=-1))@b.T)


def test_sparse_routing_is_token_local():
    """Full-sequence routing must equal prefix routing and 1-token decoding."""
    torch.manual_seed(5)
    z=torch.randn(2,6,8);b=torch.randn(5,8)
    full,m_full=sparse_forward(z,b,group_size=2,top_k=2,scale=1.)
    assert torch.equal(m_full.sum(-1),torch.full((2,6),2.))
    prefix,_=sparse_forward(z[:,:3],b,group_size=2,top_k=2,scale=1.)
    torch.testing.assert_close(prefix,full[:,:3])
    for t in range(6):
        y,m=sparse_forward(z[:,t:t+1],b,group_size=2,top_k=2,scale=1.)
        torch.testing.assert_close(y,full[:,t:t+1])
        assert torch.equal(m,m_full[:,t:t+1])


def test_sparse_future_tokens_do_not_change_earlier_routing():
    torch.manual_seed(6)
    z=torch.randn(1,5,8);b=torch.randn(5,8)
    z2=z.clone();z2[:,3:]*=100.  # e.g. very different answer/padding tokens
    _,m1=sparse_forward(z,b,group_size=2,top_k=1,scale=1.)
    _,m2=sparse_forward(z2,b,group_size=2,top_k=1,scale=1.)
    assert torch.equal(m1[:,:3],m2[:,:3])


def test_sparse_gradients_skip_unselected_groups():
    torch.manual_seed(7)
    z=torch.randn(1,3,8,requires_grad=True);b=torch.randn(5,8,requires_grad=True)
    y,m=sparse_forward(z,b,group_size=2,top_k=1,scale=1.)
    y.square().sum().backward()
    never_used=(m.sum((0,1))==0).repeat_interleave(2)
    assert torch.all(b.grad[:,never_used]==0)
    assert torch.isfinite(z.grad).all() and torch.isfinite(b.grad).all()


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


def _saved_new_tensors(fn, threshold, exclude_ptrs=()):
    """Largest tensor autograd saves for backward (numel), ignoring given storages."""
    sizes = []

    def pack(t):
        if t.numel() >= threshold and t.data_ptr() not in exclude_ptrs:
            sizes.append(t.numel())
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        fn()
    return sizes


def test_polynomial_factored_equals_dense():
    import torch.nn.functional as F
    from adapter_ops.operators import polynomial_forward
    torch.manual_seed(1)
    m, n, r = 11, 13, 4
    A = torch.randn(r, n, dtype=torch.float64); B = torch.randn(m, r, dtype=torch.float64)
    W = torch.randn(m, n, dtype=torch.float64); x = torch.randn(3, 5, n, dtype=torch.float64)
    dense = F.linear(x, adapter_delta(W, A, B, 0.7, 'polynomial', polynomial_lambda=0.25))
    torch.testing.assert_close(polynomial_forward(x, A, B, 0.7, 0.25), dense)


def test_moment_factored_equals_dense():
    import torch.nn.functional as F
    from adapter_ops.operators import moment_forward
    torch.manual_seed(2)
    m, n, r = 9, 12, 4
    A = torch.randn(r, n, dtype=torch.float64); B = torch.randn(m, r, dtype=torch.float64)
    W = torch.randn(m, n, dtype=torch.float64); x = torch.randn(2, 6, n, dtype=torch.float64)
    gate = torch.rand(r, dtype=torch.float64) * 0.95 + 0.05
    dense = F.linear(x, adapter_delta(W, A, B, 1.3, 'moment', moment_gate=gate))
    torch.testing.assert_close(moment_forward(x, A, B, gate, 1.3), dense)


def test_orthogonal_forward_equals_dense():
    import torch.nn.functional as F
    from adapter_ops.operators import orthogonal_forward
    torch.manual_seed(3)
    m, n, r = 10, 14, 4
    A = torch.randn(r, n); P = torch.randn(r, r) * 0.3
    W = torch.randn(m, n); x = torch.randn(2, 5, n)
    dense = F.linear(x, orthogonal_delta(W, A, P))
    torch.testing.assert_close(orthogonal_forward(x, W, A, P), dense, atol=1e-4, rtol=1e-4)


def test_factored_forms_never_store_a_weight_sized_tensor():
    """The dense update (m x n) is what overflows a 20 GB GPU; factored forms avoid it."""
    import torch.nn.functional as F
    from adapter_ops.operators import moment_forward, polynomial_forward
    m, n, r = 64, 96, 4
    A = torch.randn(r, n, requires_grad=True); B = torch.randn(m, r, requires_grad=True)
    W = torch.randn(m, n); x = torch.randn(2, 3, n); gate = torch.rand(r)
    big = m * n
    assert not _saved_new_tensors(lambda: polynomial_forward(x, A, B, 1.0, 0.25), big)
    assert not _saved_new_tensors(lambda: moment_forward(x, A, B, gate, 1.0), big)
    # the dense route stores one: this is what the factored form removes
    assert _saved_new_tensors(
        lambda: F.linear(x, adapter_delta(W, A, B, 1.0, 'polynomial')), big, (W.data_ptr(),))


def test_invalid_sparse_rank():
    with pytest.raises(ValueError):
        sparse_forward(torch.randn(1,3,7),torch.randn(5,7),group_size=2,top_k=1,scale=1.)


# --- moment-gate settings ------------------------------------------------------

def _volatile_tracker(**settings):
    """Tracker whose components have grown at different rates (non-trivial gates)."""
    torch.manual_seed(5)
    tracker = MomentTracker(4, **settings)
    A = torch.randn(4, 7)
    for step in range(6):
        B = torch.randn(5, 4) * torch.tensor([0.1, 1.0, 3.0, 0.5]) * (step + 1)
        tracker.update(A, B)
    return tracker


def test_moment_defaults_are_the_spec_formula():
    tracker = _volatile_tracker()
    assert (tracker.beta, tracker.penalty, tracker.floor, tracker.normalize) == (0.95, 0.5, 0.05, False)
    rel = tracker.var.sqrt() / tracker.mean.abs().clamp_min(1e-6)
    torch.testing.assert_close(tracker.gates(), (1 / (1 + 0.5 * rel)).clamp(0.05, 1.0))


def test_moment_floor_is_configurable():
    tracker = _volatile_tracker(penalty=1e6, floor=0.2)  # huge penalty: every gate hits the floor
    torch.testing.assert_close(tracker.gates(), torch.full((4,), 0.2))


def test_moment_normalized_gates_average_one():
    plain, normed = _volatile_tracker(), _volatile_tracker(normalize=True)
    assert not torch.allclose(plain.gates(), torch.ones(4))  # the check below is not trivial
    torch.testing.assert_close(normed.gates().mean(), torch.tensor(1.0))
    torch.testing.assert_close(normed.gates(), plain.gates() / plain.gates().mean())


def test_moment_normalized_equal_volatility_is_additive():
    tracker = MomentTracker(3, normalize=True)
    A = torch.ones(3, 4)
    for step in range(5):
        tracker.update(A, torch.ones(2, 3) * (step + 1))  # every component grows alike
    torch.testing.assert_close(tracker.gates(), torch.ones(3))


@pytest.mark.parametrize("settings", [dict(beta=1.0), dict(beta=-0.1), dict(penalty=-1.0),
                                      dict(floor=0.0), dict(floor=1.5)])
def test_moment_rejects_bad_settings(settings):
    with pytest.raises(ValueError):
        MomentTracker(4, **settings)


def test_moment_summary_is_plain_python():
    summary = _volatile_tracker().summary()
    assert set(summary) == {"gates", "strength_mean", "strength_std", "count"}
    assert summary["count"] == 6 and len(summary["gates"]) == 4
    assert all(isinstance(g, float) for g in summary["gates"])


# ---- route balancing (bias-based, no loss term) ------------------------------------------------
from adapter_ops.operators import sparse_forward as _sparse_forward, update_route_bias  # noqa: E402


def skewed_tokens(n_tokens=512, group_size=1, rank=8, seed=0):
    """Activations where group 0 holds most of every token's energy, so the plain router picks it nearly always."""
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(1, n_tokens, rank, generator=g) * 0.5
    z[..., :group_size] *= 20.0
    return z


def usage_entropy(mask):
    p = mask.reshape(-1, mask.shape[-1]).float().mean(0)
    p = p / p.sum()
    return float(-(p[p > 0] * p[p > 0].log()).sum() / torch.tensor(float(p.numel())).log())


def test_a_zero_route_bias_picks_the_same_groups_as_no_bias():
    z, B = skewed_tokens(), torch.randn(5, 8)
    out0, mask0 = _sparse_forward(z, B, group_size=2, top_k=1, scale=1.0)
    out1, mask1 = _sparse_forward(z, B, group_size=2, top_k=1, scale=1.0, route_bias=torch.zeros(4))
    assert torch.equal(mask0, mask1) and torch.equal(out0, out1)


def test_the_bias_changes_which_groups_run_but_not_how_strongly():
    z, B = skewed_tokens(), torch.randn(5, 8)
    bias = torch.tensor([-10.0, 0.0, 0.0, 0.0])                       # push the favourite group out
    out, mask = _sparse_forward(z, B, group_size=2, top_k=1, scale=1.0, route_bias=bias)
    assert mask[..., 0].sum() == 0 and torch.all(mask.sum(-1) == 1)
    expected = torch.nn.functional.linear(z * mask.repeat_interleave(2, dim=-1), B)
    torch.testing.assert_close(out, expected)                          # a 0/1 gate: no rescaling


def test_updating_the_bias_from_usage_spreads_tokens_over_the_groups():
    z, B = skewed_tokens(group_size=1), torch.randn(5, 8)
    bias = torch.zeros(8)
    _, mask = _sparse_forward(z, B, group_size=1, top_k=1, scale=1.0, route_bias=bias)
    before = usage_entropy(mask)
    for _ in range(400):
        _, mask = _sparse_forward(z, B, group_size=1, top_k=1, scale=1.0, route_bias=bias)
        update_route_bias(bias, mask, top_k=1, rate=0.01)
    after = usage_entropy(mask)
    assert before < 0.3 and after > 0.95                              # collapsed router -> nearly even
    assert bias[0] < 0 < bias[1:].max()                               # the favourite was penalised


def test_the_update_targets_top_k_over_n_groups_and_takes_the_right_sign():
    mask = torch.zeros(100, 4)
    mask[:, 0] = 1.0
    mask[:50, 1] = 1.0                                                # usage 1.0, 0.5, 0, 0 with top_k=2 -> even = 0.5
    bias = torch.zeros(4)
    update_route_bias(bias, mask, top_k=2, rate=0.1)
    torch.testing.assert_close(bias, torch.tensor([-0.1, 0.0, 0.1, 0.1]))   # over, exactly even, under, under


def test_two_groups_per_token_also_balance():
    z, B = skewed_tokens(group_size=2), torch.randn(5, 8)
    bias = torch.zeros(4)
    for _ in range(400):
        _, mask = _sparse_forward(z, B, group_size=2, top_k=2, scale=1.0, route_bias=bias)
        update_route_bias(bias, mask, top_k=2, rate=0.01)
    assert usage_entropy(mask) > 0.95 and torch.all(mask.sum(-1) == 2)
