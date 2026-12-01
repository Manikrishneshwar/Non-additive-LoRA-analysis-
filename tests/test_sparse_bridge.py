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

    def install(top_k, group_size=2):
        monkeypatch.setenv("COMPOSE_LORA_OPERATOR", "sparse")
        monkeypatch.setenv("COMPOSE_GROUP_SIZE", str(group_size))
        monkeypatch.setenv("COMPOSE_TOP_K", str(top_k))
        PeftLoraLinear._compose_op_patched = False
        from adapter_ops.peft_bridge import install as do_install
        do_install()
        return saved[0]

    yield install
    (PeftLoraLinear.forward, PeftLoraLinear.get_delta_weight,
     peft.get_peft_model, peft.PeftModel.save_pretrained) = saved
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
