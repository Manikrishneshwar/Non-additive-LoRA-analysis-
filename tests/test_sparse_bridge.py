"""Bridge-level checks for the sparse operator on a toy PEFT model.

These exercise the patched PEFT forward that train.py/evaluate.py actually
use. They need peft==0.19.1 (the bridge is pinned to it) and are skipped
otherwise. Run with `python -m pytest` from the repo root.
"""
import json

import pytest
import torch

peft = pytest.importorskip("peft")
if peft.__version__ != "0.19.1":
    pytest.skip("bridge is pinned to peft 0.19.1", allow_module_level=True)

from peft import LoraConfig  # noqa: E402
from peft.tuners.lora.layer import Linear as PeftLoraLinear  # noqa: E402

TEACHER = "_sd_teacher"  # same adapter name upstream's SelfDistillation uses


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(16, 12, bias=False)

    def forward(self, x):
        return self.proj(x)


@pytest.fixture
def bridge(monkeypatch):
    """Install the sparse bridge for one test, then restore PEFT exactly.

    Returns install(top_k) -> PEFT's original LoRA forward (reference path).
    """
    saved = (PeftLoraLinear.forward, PeftLoraLinear.get_delta_weight,
             peft.get_peft_model, peft.PeftModel.save_pretrained)
    own_update_layer = PeftLoraLinear.__dict__.get("update_layer")   # None: inherited from LoraLayer
    own_delete_adapter = PeftLoraLinear.__dict__.get("delete_adapter")

    def install(top_k, group_size=2, balance=0.0):
        monkeypatch.setenv("COMPOSE_LORA_OPERATOR", "sparse")
        monkeypatch.setenv("COMPOSE_GROUP_SIZE", str(group_size))
        monkeypatch.setenv("COMPOSE_TOP_K", str(top_k))
        if balance:
            monkeypatch.setenv("COMPOSE_ROUTE_BALANCE", str(balance))
        else:
            monkeypatch.delenv("COMPOSE_ROUTE_BALANCE", raising=False)
        PeftLoraLinear._compose_op_patched = False
        from adapter_ops.peft_bridge import install as do_install
        do_install()
        return saved[0]

    yield install
    (PeftLoraLinear.forward, PeftLoraLinear.get_delta_weight,
     peft.get_peft_model, peft.PeftModel.save_pretrained) = saved
    for attr, own in (("update_layer", own_update_layer), ("delete_adapter", own_delete_adapter)):
        if own is None:
            if attr in PeftLoraLinear.__dict__:
                delattr(PeftLoraLinear, attr)
        else:
            setattr(PeftLoraLinear, attr, own)
    PeftLoraLinear._compose_op_patched = False


def make_model(rank=8, seed=0):
    torch.manual_seed(seed)
    cfg = LoraConfig(r=rank, lora_alpha=2 * rank, target_modules=["proj"],
                     lora_dropout=0.0)
    model = peft.get_peft_model(Toy(), cfg)
    layer = model.base_model.model.proj
    with torch.no_grad():  # B starts at zero; make the adapter matter
        layer.lora_B["default"].weight.normal_(0, 0.5)
    model.eval()
    return model, layer


def test_full_sequence_equals_prefix_and_token_by_token(bridge):
    """The property the old sequence-mean router violated."""
    bridge(top_k=1)
    model, _ = make_model()
    x = torch.randn(2, 7, 16)
    with torch.no_grad():
        full = model(x)
        torch.testing.assert_close(model(x[:, :4]), full[:, :4])
        stepped = torch.cat([model(x[:, t:t + 1]) for t in range(7)], dim=1)
    torch.testing.assert_close(full, stepped)


def test_all_groups_active_matches_additive_lora(bridge):
    original_forward = bridge(top_k=4)  # 4 groups of rank 2 == rank 8
    model, layer = make_model()
    x = torch.randn(2, 5, 16)
    with torch.no_grad():
        torch.testing.assert_close(model(x), original_forward(layer, x))


def test_all_groups_active_is_bit_identical_with_bf16_base_and_fp32_adapters(bridge):
    """The real model's dtype mix: PEFT keeps adapters in fp32 on a bf16 base and adds
    in promoted precision, rounding once. Rounding the residual to bf16 first (an
    earlier bridge bug) made every non-additive arm differ slightly from the baseline."""
    original_forward = bridge(top_k=4)
    torch.manual_seed(0)
    cfg = LoraConfig(r=8, lora_alpha=16, target_modules=["proj"], lora_dropout=0.0)
    model = peft.get_peft_model(Toy().to(torch.bfloat16), cfg)
    layer = model.base_model.model.proj
    assert layer.lora_A["default"].weight.dtype == torch.float32  # PEFT autocast
    with torch.no_grad():
        layer.lora_B["default"].weight.normal_(0, 0.5)
    model.eval()
    x = torch.randn(3, 9, 16).to(torch.bfloat16)
    with torch.no_grad():
        out = model(x)
        assert out.dtype == torch.bfloat16
        assert torch.equal(out, original_forward(layer, x))


def test_top1_is_actually_sparse(bridge):
    original_forward = bridge(top_k=1)
    model, layer = make_model()
    x = torch.randn(2, 5, 16)
    with torch.no_grad():
        assert not torch.allclose(model(x), original_forward(layer, x), atol=1e-4)


def test_teacher_adapter_is_faithful_snapshot(bridge):
    """Mirrors upstream SelfDistillation: add_adapter, copy weights, swap."""
    bridge(top_k=1)
    model, _ = make_model()
    model.add_adapter(TEACHER, model.peft_config["default"])
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, p in params.items():
            if f".{TEACHER}." in name:
                p.copy_(params[name.replace(f".{TEACHER}.", ".default.")])
    x = torch.randn(2, 5, 16)
    with torch.no_grad():
        model.set_adapter(TEACHER)
        teacher_out = model(x)
        model.set_adapter("default")
        student_out = model(x)
    torch.testing.assert_close(teacher_out, student_out)


def test_gradients_reach_both_factors(bridge):
    bridge(top_k=2)
    model, layer = make_model()
    model.train()
    model(torch.randn(2, 5, 16)).square().sum().backward()
    a_grad = layer.lora_A["default"].weight.grad
    b_grad = layer.lora_B["default"].weight.grad
    assert a_grad is not None and torch.isfinite(a_grad).all()
    assert b_grad is not None and torch.isfinite(b_grad).all()
    assert b_grad.abs().sum() > 0


def test_route_stats_written_on_save_then_reset(bridge, tmp_path):
    bridge(top_k=1)
    model, _ = make_model()
    model.train()
    x = torch.randn(2, 5, 16)  # 10 tokens
    model(x)
    model.save_pretrained(str(tmp_path / "task0"))
    stats = json.loads((tmp_path / "task0" / "route_stats.json").read_text())
    assert stats["top_k"] == 1 and stats["group_size"] == 2
    (name, entry), = stats["modules"].items()
    assert name.endswith("proj")
    assert entry["tokens"] == 10
    assert len(entry["counts"]) == 4 and sum(entry["counts"]) == 10  # top_k=1
    model(x)  # counters were reset by the save
    model.save_pretrained(str(tmp_path / "task1"))
    again = json.loads((tmp_path / "task1" / "route_stats.json").read_text())
    assert next(iter(again["modules"].values()))["tokens"] == 10


def test_route_stats_ignore_eval_and_teacher(bridge, tmp_path):
    bridge(top_k=2)
    model, _ = make_model()
    model.add_adapter(TEACHER, model.peft_config["default"])
    model.set_adapter(TEACHER)
    model.train()
    model(torch.randn(2, 5, 16))  # teacher adapter active: not counted
    model.set_adapter("default")
    model.eval()
    model(torch.randn(2, 5, 16))  # eval mode: not counted
    model.save_pretrained(str(tmp_path / "t"))
    assert not (tmp_path / "t" / "route_stats.json").exists()


# ---- route balancing: the state has to survive what the training pipeline does with adapters ----
def usage_entropy(mask):
    p = mask.reshape(-1, mask.shape[-1]).float().mean(0)
    p = p / p.sum()
    return float(-(p[p > 0] * p[p > 0].log()).sum() / torch.tensor(float(p.numel())).log())


def test_balancing_is_off_by_default_and_adds_no_state(bridge):
    bridge(top_k=1)
    _, layer = make_model()
    assert not hasattr(layer, "lora_route")


def test_balancing_gives_each_adapter_a_frozen_bias_and_the_teacher_copy_is_exact(bridge):
    bridge(top_k=1, balance=0.01)
    model, layer = make_model()
    bias = layer.lora_route["default"].bias
    assert bias.shape == (4,) and bias.dtype == torch.float32 and not bias.requires_grad
    with torch.no_grad():
        bias.copy_(torch.tensor([0.3, -0.1, 0.0, 0.2]))
    model.add_adapter(TEACHER, model.peft_config["default"])
    params = dict(model.named_parameters())
    assert any(n.endswith(f"lora_route.{TEACHER}.bias") for n in params)
    with torch.no_grad():                       # upstream SelfDistillation's copy, by parameter name
        for name, p in params.items():
            if f".{TEACHER}." in name:
                p.copy_(params[name.replace(f".{TEACHER}.", ".default.")])
    torch.testing.assert_close(layer.lora_route[TEACHER].bias, bias)
    assert not layer.lora_route[TEACHER].bias.requires_grad
    assert not [n for n, p in model.named_parameters() if p.requires_grad and "lora_route" in n]   # not optimised
    x = torch.randn(2, 5, 16)
    with torch.no_grad():
        model.set_adapter(TEACHER)
        teacher_out = model(x)
        model.set_adapter("default")
        torch.testing.assert_close(teacher_out, model(x))


def test_the_bias_moves_only_in_student_training_forwards(bridge):
    bridge(top_k=1, balance=0.01)
    model, layer = make_model()
    model.add_adapter(TEACHER, model.peft_config["default"])
    x = torch.randn(4, 8, 16)
    model.eval()
    model(x)
    assert not layer.lora_route["default"].bias.any()               # eval: no update
    model.train()
    model.set_adapter(TEACHER)
    model(x)
    assert not layer.lora_route[TEACHER].bias.any()                 # teacher: never updated
    model.set_adapter("default")
    model(x)
    assert layer.lora_route["default"].bias.any()                   # student, training: updated


def test_balancing_spreads_a_collapsed_router(bridge):
    """The planned step (0.002) on a router where group 0 wins most tokens. A step far larger than the
    spread of the groups' energy shares (0.01 on a 30x skew) makes all tokens switch group together."""
    from adapter_ops.operators import sparse_forward
    bridge(top_k=1, group_size=2, balance=0.002)
    model, layer = make_model()
    with torch.no_grad():
        layer.lora_A["default"].weight[:2] *= 5.0                   # group 0 now wins most tokens
    x = torch.randn(8, 16, 16)
    z = torch.nn.functional.linear(x, layer.lora_A["default"].weight)
    B = layer.lora_B["default"].weight
    _, plain = sparse_forward(z, B, group_size=2, top_k=1, scale=1.0)
    model.train()
    for _ in range(500):
        model(x)
    _, balanced = sparse_forward(z, B, group_size=2, top_k=1, scale=1.0, route_bias=layer.lora_route["default"].bias)
    assert usage_entropy(plain) < 0.7 and usage_entropy(balanced) > 0.9


def test_the_bias_is_saved_with_the_adapter_and_restored_by_from_pretrained(bridge, tmp_path):
    from safetensors.torch import load_file
    bridge(top_k=1, balance=0.01)
    model, layer = make_model()
    with torch.no_grad():
        layer.lora_route["default"].bias.copy_(torch.tensor([0.4, -0.2, 0.1, 0.0]))
    model.save_pretrained(str(tmp_path / "ck"))
    saved = load_file(str(next((tmp_path / "ck").glob("adapter_model.safetensors"))))
    assert any("lora_route" in k for k in saved), list(saved)
    torch.manual_seed(0)                                             # the same base weights make_model() built
    fresh = peft.PeftModel.from_pretrained(Toy(), str(tmp_path / "ck"))
    restored = fresh.base_model.model.proj.lora_route["default"].bias
    torch.testing.assert_close(restored, torch.tensor([0.4, -0.2, 0.1, 0.0]))
    x = torch.randn(3, 6, 16)
    fresh.eval()
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(fresh(x), model(x))              # evaluation routes the way training did


def test_a_missing_route_bias_fails_loudly_when_balancing_is_on(bridge):
    bridge(top_k=1, balance=0.01)
    model, layer = make_model()
    del layer.lora_route["default"]
    with pytest.raises(RuntimeError, match="no route bias"):
        model(torch.randn(2, 4, 16))


def test_deleting_the_teacher_removes_its_bias_so_the_checkpoint_holds_only_the_students(bridge, tmp_path):
    from safetensors.torch import load_file
    bridge(top_k=1, balance=0.01)
    model, layer = make_model()
    model.add_adapter(TEACHER, model.peft_config["default"])
    assert TEACHER in layer.lora_route
    model.delete_adapter(TEACHER)                                    # upstream does this before it saves
    assert TEACHER not in layer.lora_route and "default" in layer.lora_route
    model.save_pretrained(str(tmp_path / "ck"))
    keys = [k for k in load_file(str(next((tmp_path / "ck").glob("adapter_model.safetensors")))) if "lora_route" in k]
    assert keys == ["base_model.model.proj.lora_route.bias"]
    # and the next task can build a teacher again
    model.add_adapter(TEACHER, model.peft_config["default"])
    assert TEACHER in layer.lora_route
