"""The orthogonal bridge on a toy PEFT model, following upstream ComposeCL's adapter lifecycle.

Upstream (pinned 6139ba3) per task, merged allocation:
  get_peft_model -> [t > 0, anchored: SelfDistillation / GenerativeReplay call
  model.add_adapter(TEACHER), copy every '.default.' parameter into '.TEACHER.', freeze
  '.TEACHER.' parameters, set_adapter('default')] -> train (teacher forwards under no_grad,
  replay generation under inference_mode) -> delete_adapter(TEACHER) -> merge_and_unload ->
  get_peft_model(merged) for the next task.
Needs peft==0.19.1 (skipped otherwise).
"""
import json

import pytest
import torch
import torch.nn.functional as F

peft = pytest.importorskip('peft')
if peft.__version__ != '0.19.1':
    pytest.skip('the bridge is pinned to peft 0.19.1', allow_module_level=True)

from peft import LoraConfig  # noqa: E402
from peft.tuners.lora.layer import Linear as LoraLinear  # noqa: E402

from adapter_ops.operators import orthogonal_delta  # noqa: E402
from ortho import bridge as ortho_bridge  # noqa: E402

IN, MID, OUT, R = 40, 32, 24, 4
TEACHER = '_sd_teacher'


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.up = torch.nn.Linear(IN, MID, bias=False)
        self.down = torch.nn.Linear(MID, OUT, bias=False)

    def forward(self, x):
        return self.down(torch.tanh(self.up(x)))


@pytest.fixture
def installed(monkeypatch, tmp_path):
    monkeypatch.setenv('ORTHO_STATS_DIR', str(tmp_path))
    ortho_bridge.install()
    yield tmp_path
    ortho_bridge.uninstall()


def cfg():
    return LoraConfig(r=R, lora_alpha=2 * R, target_modules=['up', 'down'], lora_dropout=0.0)


def build(seed=0, dtype=torch.float32):
    torch.manual_seed(seed)
    return peft.get_peft_model(Toy().to(dtype), cfg())


def layers(model):
    return [m for m in model.modules() if isinstance(m, LoraLinear)]


def randomize_skew(model, adapter='default', std=0.3):
    with torch.no_grad():
        for layer in layers(model):
            layer.lora_skew[adapter].weight.normal_(0, std)


def add_teacher_like_upstream(model):
    """core/self_distillation.py SelfDistillation.__init__, verbatim logic."""
    model.add_adapter(TEACHER, model.peft_config['default'])
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, param in params.items():
            if f'.{TEACHER}.' in name:
                src = name.replace(f'.{TEACHER}.', '.default.')
                if src in params:
                    param.data.copy_(params[src].data)
    model.set_adapter('default')
    for name, p in model.named_parameters():
        if f'.{TEACHER}.' in name:
            p.requires_grad_(False)


def trainable(model):
    return {n for n, p in model.named_parameters() if p.requires_grad}


def test_only_A_and_skew_train_and_B_stays_frozen(installed):
    model = build()
    names = trainable(model)
    assert names and all('lora_A.default' in n or 'lora_skew.default' in n for n in names)
    assert sum('lora_skew' in n for n in names) == 2
    model.set_adapter('default')  # PEFT re-enables every active adapter module here
    assert not any('lora_B' in n for n in trainable(model))
    expected = R * IN + R * MID + 2 * R * R  # A of both layers plus their two r x r skews
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == expected


def test_zero_skew_is_the_frozen_model(installed):
    model = build()
    x = torch.randn(3, 5, IN)
    with model.disable_adapter():
        base = model(x)
    torch.testing.assert_close(model(x), base)


def test_forward_is_W_Q_and_gradients_reach_A_and_skew(installed):
    model = build()
    randomize_skew(model)
    x = torch.randn(2, 7, IN)
    out = model(x)
    up, down = layers(model)

    def dense(layer):
        W = layer.get_base_layer().weight
        return W + orthogonal_delta(W, layer.lora_A['default'].weight,
                                    layer.lora_skew['default'].weight)
    ref = F.linear(torch.tanh(F.linear(x, dense(up))), dense(down))
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
    out.square().mean().backward()
    for layer in (up, down):
        assert layer.lora_skew['default'].weight.grad.abs().sum() > 0
        assert layer.lora_A['default'].weight.grad.abs().sum() > 0
        assert layer.lora_B['default'].weight.grad is None


def test_teacher_adapter_gets_a_copied_frozen_skew_and_matches_the_student(installed):
    model = build()
    randomize_skew(model)
    x = torch.randn(2, 6, IN)
    with torch.no_grad():
        student = model(x)
    add_teacher_like_upstream(model)
    for layer in layers(model):
        assert TEACHER in layer.lora_skew
        torch.testing.assert_close(layer.lora_skew[TEACHER].weight,
                                   layer.lora_skew['default'].weight)
        assert not layer.lora_skew[TEACHER].weight.requires_grad
        assert not layer.lora_A[TEACHER].weight.requires_grad
        assert layer.lora_skew['default'].weight.requires_grad
    model.set_adapter(TEACHER)
    model.eval()
    with torch.no_grad():
        teacher = model(x)  # crashed with the shared bridge (no compose_skew__sd_teacher)
    torch.testing.assert_close(teacher, student)
    model.set_adapter('default')
    model.train()
    assert not any(TEACHER in n for n in trainable(model))
    assert not any('lora_B' in n for n in trainable(model))


def test_no_grad_cache_tracks_optimizer_steps(installed):
    model = build()
    randomize_skew(model)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    x = torch.randn(2, 4, IN)
    for _ in range(3):
        with torch.no_grad():
            cached = model(x)  # fills / reuses the cache
        with torch.enable_grad():
            fresh = model(x)
        torch.testing.assert_close(cached, fresh.detach(), atol=1e-6, rtol=1e-5)
        opt.zero_grad()
        fresh.square().mean().backward()
        opt.step()  # in-place update bumps the version counters: the cache must miss
    with torch.enable_grad():
        fresh = model(x).detach()
    with torch.inference_mode():  # replay generation runs under inference_mode
        torch.testing.assert_close(model(x), fresh, atol=1e-6, rtol=1e-5)


def test_delete_teacher_then_merge_writes_W_Q_and_stats(installed):
    model = build()
    randomize_skew(model, std=0.5)
    add_teacher_like_upstream(model)
    model.delete_adapter(TEACHER)
    for layer in layers(model):
        assert TEACHER not in layer.lora_skew and TEACHER not in layer.lora_A
    x = torch.randn(2, 5, IN)
    with torch.no_grad():
        before = model(x)
    expected = {}
    for name, layer in model.named_modules():
        if isinstance(layer, LoraLinear):
            W = layer.get_base_layer().weight.detach().clone()
            expected[name] = W + orthogonal_delta(W, layer.lora_A['default'].weight,
                                                  layer.lora_skew['default'].weight)
    merged = model.merge_and_unload()
    torch.testing.assert_close(merged.up.weight, expected['base_model.model.up'])
    with torch.no_grad():
        torch.testing.assert_close(merged(x), before, atol=1e-5, rtol=1e-5)
    lines = (installed / 'orth_stats.jsonl').read_text().splitlines()
    rec = json.loads(lines[0])
    assert rec['merge_index'] == 0 and rec['summary']['n_modules'] == 2
    assert set(rec['modules']) == {'up', 'down'}  # on Qwen: model.layers.0.self_attn.q_proj, ...
    stats = rec['modules']['up']
    assert stats['rotation_fro'] > 1e-3 and stats['orth_error'] < 1e-4
    assert stats['rownorm_drift_max'] < 1e-5  # fp32 weights: W Q keeps row norms exactly
    # next task: a fresh adapter on the merged weights starts at the identity again
    model2 = peft.get_peft_model(merged, cfg())
    with torch.no_grad():
        torch.testing.assert_close(model2(x), before, atol=1e-5, rtol=1e-5)
    model2.merge_and_unload()
    second = json.loads((installed / 'orth_stats.jsonl').read_text().splitlines()[1])
    assert second['merge_index'] == 1
    assert second['summary']['rotation_fro_max'] == 0.0


def test_bf16_base_with_fp32_adapters(installed):
    model = build(dtype=torch.bfloat16)
    for layer in layers(model):
        assert layer.lora_skew['default'].weight.dtype == torch.float32  # upcast like lora_A
        assert layer.lora_A['default'].weight.dtype == torch.float32
    randomize_skew(model)
    x = torch.randn(2, 3, IN, dtype=torch.bfloat16)
    out = model(x)
    assert out.dtype == torch.bfloat16
    out.float().square().mean().backward()
    add_teacher_like_upstream(model)
    assert layers(model)[0].lora_skew[TEACHER].weight.dtype == torch.float32
    model.delete_adapter(TEACHER)
    merged = model.merge_and_unload()
    assert merged.up.weight.dtype == torch.bfloat16


def test_refuses_to_run_alongside_the_shared_bridge(monkeypatch):
    monkeypatch.setattr(LoraLinear, '_compose_op_patched', True, raising=False)
    with pytest.raises(RuntimeError, match='shared'):
        ortho_bridge.install()


def test_uninstall_restores_peft(installed):
    ortho_bridge.uninstall()
    model = build()
    assert not any('lora_skew' in n for n, _ in model.named_parameters())
    ortho_bridge.install()  # the fixture uninstalls again
