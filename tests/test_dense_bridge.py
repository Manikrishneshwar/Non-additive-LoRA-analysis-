"""Bridge-level checks for the dense-update operators on a toy PEFT model.

The memory-lean forwards (factored for polynomial and moment-gated, recomputed in
backward for hadamard and orthogonal) must match the dense formulas in output
and gradient, and must not keep a weight-sized tensor for backward: that is what
overflows a 20 GB GPU slice. Needs peft==0.19.1 (skipped otherwise).
"""
import pytest
import torch
import torch.nn.functional as F

peft = pytest.importorskip("peft")
if peft.__version__ != "0.19.1":
    pytest.skip("bridge is pinned to peft 0.19.1", allow_module_level=True)

from peft import LoraConfig  # noqa: E402
from peft.tuners.lora.layer import Linear as PeftLoraLinear  # noqa: E402

from adapter_ops.operators import adapter_delta, orthogonal_delta  # noqa: E402

IN, OUT, R = 64, 48, 4
OPS = ["hadamard", "polynomial", "moment", "orthogonal"]


class Wide(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(IN, OUT, bias=False)

    def forward(self, x):
        return self.proj(x)


@pytest.fixture
def bridge(monkeypatch):
    """Install the bridge for one operator, then restore PEFT exactly."""
    saved = (PeftLoraLinear.forward, PeftLoraLinear.get_delta_weight,
             peft.get_peft_model, peft.PeftModel.save_pretrained)

    def install(operator):
        monkeypatch.setenv("COMPOSE_LORA_OPERATOR", operator)
        monkeypatch.setenv("COMPOSE_POLY_LAMBDA", "0.25")
        PeftLoraLinear._compose_op_patched = False
        from adapter_ops.peft_bridge import install as do_install
        do_install()

    yield install
    (PeftLoraLinear.forward, PeftLoraLinear.get_delta_weight,
     peft.get_peft_model, peft.PeftModel.save_pretrained) = saved
    PeftLoraLinear._compose_op_patched = False


def build(dtype=torch.float32, seed=0):
    torch.manual_seed(seed)
    cfg = LoraConfig(r=R, lora_alpha=2 * R, target_modules=["proj"], lora_dropout=0.0)
    model = peft.get_peft_model(Wide().to(dtype), cfg)
    layer = model.base_model.model.proj
    with torch.no_grad():
        layer.lora_B["default"].weight.normal_(0, 0.3)
        if hasattr(layer, "compose_skew_default"):
            layer.compose_skew_default.normal_(0, 0.2)
    return model, layer


def reference(layer, x, op):
    """base(x) + dense update applied directly: the formulas the bridge must equal."""
    A, B = layer.lora_A["default"].weight, layer.lora_B["default"].weight
    W, scale = layer.get_base_layer().weight, layer.scaling["default"]
    if op == "orthogonal":
        delta = orthogonal_delta(W, A, layer.compose_skew_default)
    elif op == "moment":
        delta = adapter_delta(W, A, B, scale, "moment", moment_gate=torch.ones(R))
    else:
        delta = adapter_delta(W, A, B, scale, op, polynomial_lambda=0.25)
    return layer.get_base_layer()(x) + F.linear(x, delta)


def trainable(layer, op):
    names = ["lora_A", "lora_B"] if op != "orthogonal" else ["lora_A"]
    params = [getattr(layer, n)["default"].weight for n in names]
    if op == "orthogonal":
        params.append(layer.compose_skew_default)
    return params


@pytest.mark.parametrize("op", OPS)
def test_output_matches_dense_formula(bridge, op):
    bridge(op)
    model, layer = build()
    model.eval()
    x = torch.randn(2, 5, IN)
    with torch.no_grad():
        out = model(x)
        torch.testing.assert_close(out, reference(layer, x, op), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("op", OPS)
def test_gradients_match_dense_formula(bridge, op):
    bridge(op)
    model, layer = build()
    model.train()
    x = torch.randn(2, 5, IN)
    params = trainable(layer, op)
    model(x).square().sum().backward()
    got = [p.grad.clone() for p in params]
    for p in params:
        p.grad = None
    reference(layer, x, op).square().sum().backward()
    for g, p in zip(got, params):
        torch.testing.assert_close(g, p.grad, atol=1e-3, rtol=1e-3)


def _saved_weight_sized(fn, weight):
    """Shapes of weight-sized tensors autograd stores that are not the weight itself."""
    shapes = []

    def pack(t):
        if t.numel() >= weight.numel() and t.data_ptr() != weight.data_ptr():
            shapes.append(tuple(t.shape))
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        fn()
    return shapes


@pytest.mark.parametrize("op", OPS)
def test_no_weight_sized_tensor_is_kept_for_backward(bridge, op):
    bridge(op)
    model, layer = build(dtype=torch.bfloat16)  # bf16 base: a fp32 weight copy would be new storage
    model.train()
    x = torch.randn(2, 5, IN, dtype=torch.bfloat16)
    assert _saved_weight_sized(lambda: model(x), layer.get_base_layer().weight) == []


def test_the_dense_route_does_keep_one(bridge):
    """Sensitivity check: the pattern the fix removes must register in this test."""
    bridge("hadamard")
    model, layer = build(dtype=torch.bfloat16)
    W = layer.get_base_layer().weight
    A, B = layer.lora_A["default"].weight, layer.lora_B["default"].weight
    x = torch.randn(2, 5, IN)
    dense = lambda: F.linear(x, adapter_delta(W.to(A.dtype), A, B, 2.0, "hadamard"))
    assert _saved_weight_sized(dense, W)
