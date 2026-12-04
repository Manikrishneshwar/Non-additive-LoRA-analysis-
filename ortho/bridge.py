"""PEFT 0.19.1 bridge for the orthogonal operator only (replaces the shared bridge's
orthogonal path for runs launched through ortho/run.py).

    W' = W Q,  Q = (I - S)(I + S)^-1,  S = A^T (P - P^T) A        (B unused)

Installed at interpreter start by ortho/hooks/sitecustomize.py when ORTHO_BRIDGE=1. The
operator math is the shared, tested code in adapter_ops/operators.py; this module only
changes how the skew generator P is attached to PEFT, which is what broke anchored runs.

What differs from adapter_ops/peft_bridge.py, and why
-----------------------------------------------------
1. P lives in a `lora_skew` ModuleDict (one entry per adapter, a module with `.weight`),
   and `lora_skew` is added to the layer's `adapter_layer_names`. PEFT then treats P like
   lora_A: created for *every* adapter (upstream adds its self-distillation / replay
   teachers with model.add_adapter, which bypasses get_peft_model, so the shared bridge
   never gave them a P and the teacher forward crashed at task 2), upcast to fp32 with the
   other adapter weights, made trainable only for the active adapter by set_adapter, and
   removed by delete_adapter. Its name, `...lora_skew.<adapter>.weight`, also matches
   upstream's name-based teacher copy (`.default.` -> `._sd_teacher.`) and freeze.
2. lora_B stays frozen. PEFT's set_adapter("default") turns requires_grad back on for
   every active adapter module, which silently re-enabled B in the shared bridge (B gets
   no gradient, but it was counted as trainable and entered SI and resume state).
3. Frozen-weight forwards with grad disabled (teacher forwards and replay generation, which
   dominate anchored runs) reuse the r x r core D and the m x r product W A^T instead of
   recasting W to fp32 at every decoding step. The cache is keyed on the tensors' storage
   and version counters and cleared whenever an adapter is created or deleted.
4. Every merge appends the geometry of each merged update (ortho/geometry.py) to
   $ORTHO_STATS_DIR/orth_stats.jsonl, one line per task.
"""
from __future__ import annotations

import json
import os

SKEW = 'lora_skew'
PEFT_VERSION = '0.19.1'
_ORIGINALS: dict = {}


def install():
    import torch
    from torch import nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    import peft
    from peft.tuners.lora import LoraModel
    from peft.tuners.lora.layer import LoraLayer, Linear as LoraLinear

    from adapter_ops.operators import orthogonal_delta, orthogonal_forward, orthogonal_low_rank_core
    from ortho.geometry import cayley_stats, summarize

    if getattr(peft, '__version__', '') != PEFT_VERSION:
        raise RuntimeError(f'ortho bridge needs peft=={PEFT_VERSION}; found '
                           f'{getattr(peft, "__version__", "unknown")}')
    if getattr(LoraLinear, '_compose_op_patched', False):
        raise RuntimeError('the shared adapter_ops bridge is also installed; launch orthogonal '
                           'runs through ortho/run.py (it keeps COMPOSE_LORA_OPERATOR=additive)')
    if _ORIGINALS:
        return

    class Skew(nn.Module):
        """Holds the r x r skew generator P (only P - P^T is used). Starts at 0, so Q = I."""

        def __init__(self, rank, device=None, dtype=None):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(rank, rank, device=device, dtype=dtype))

    _ORIGINALS.update(
        update_layer=LoraLayer.__dict__['update_layer'],
        set_adapter=LoraLayer.__dict__.get('set_adapter'),
        delete_adapter=LoraLayer.__dict__.get('delete_adapter'),
        forward=LoraLinear.__dict__['forward'],
        get_delta_weight=LoraLinear.__dict__['get_delta_weight'],
        merge_and_unload=LoraModel.__dict__.get('merge_and_unload'),
    )
    base_set_adapter = LoraLayer.set_adapter
    base_delete_adapter = LoraLayer.delete_adapter
    base_merge_and_unload = LoraModel.merge_and_unload
    original_update = _ORIGINALS['update_layer']
    original_forward = _ORIGINALS['forward']
    original_delta = _ORIGINALS['get_delta_weight']
    stats_dir = os.environ.get('ORTHO_STATS_DIR')
    recording: dict = {}  # module name -> stats, filled only inside merge_and_unload

    def is_ortho(layer):
        return isinstance(layer, LoraLinear) and SKEW in layer.adapter_layer_names

    def update_layer(self, adapter_name, r, *args, **kwargs):
        if not isinstance(self, LoraLinear):
            return original_update(self, adapter_name, r, *args, **kwargs)
        if not isinstance(self.get_base_layer(), nn.Linear):
            raise RuntimeError('ortho bridge supports nn.Linear projections only')
        if SKEW not in self.adapter_layer_names:
            setattr(self, SKEW, nn.ModuleDict())
            self.adapter_layer_names = tuple(self.adapter_layer_names) + (SKEW,)
        out = original_update(self, adapter_name, r, *args, **kwargs)
        A = self.lora_A[adapter_name].weight
        getattr(self, SKEW)[adapter_name] = Skew(A.shape[0], device=A.device, dtype=A.dtype)
        self.__dict__.setdefault('_ortho_cache', {}).pop(adapter_name, None)
        config = kwargs.get('config', args[1] if len(args) > 1 else None)
        # trainable only if active (PEFT's own rule for lora_A); B frozen by set_adapter below
        self.set_adapter(self.active_adapters,
                         inference_mode=bool(getattr(config, 'inference_mode', False)))
        return out

    def set_adapter(self, adapter_names, inference_mode=False):
        base_set_adapter(self, adapter_names, inference_mode=inference_mode)
        if is_ortho(self):
            for module in self.lora_B.values():
                module.requires_grad_(False)

    def delete_adapter(self, adapter_name):
        self.__dict__.get('_ortho_cache', {}).pop(adapter_name, None)
        return base_delete_adapter(self, adapter_name)

    def recompute(fn, *tensors):
        """Under grad, recompute the branch in backward: it builds a weight-sized fp32 copy
        of W that must not be stored for backward (252 of them do not fit 20 GB)."""
        if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
            return checkpoint(fn, *tensors, use_reentrant=False)
        return fn(*tensors)

    def frozen_factors(self, adapter, W, A, P):
        """(D, W A^T) for a forward without grad, cached until any of W, A, P changes."""
        key = tuple((t.data_ptr(), t._version) for t in (W, A, P))
        cache = self.__dict__.setdefault('_ortho_cache', {})
        hit = cache.get(adapter)
        if hit is not None and hit[0] == key:
            return hit[1], hit[2]
        D = orthogonal_low_rank_core(A, P).to(A.dtype)
        WU = W.to(A.dtype) @ A.T
        cache[adapter] = (key, D, WU)
        return D, WU

    def forward(self, x, *args, **kwargs):
        if not is_ortho(self) or self.disable_adapters or self.merged:
            return original_forward(self, x, *args, **kwargs)
        if kwargs.get('adapter_names') is not None:
            raise RuntimeError('ortho bridge does not support mixed-adapter batches')
        result = self.base_layer(x, *args, **kwargs)
        result_dtype = result.dtype  # PEFT adds in promoted precision, casts once at the end
        W = self.get_base_layer().weight
        for adapter in self.active_adapters:
            if adapter not in self.lora_A:
                continue
            A = self.lora_A[adapter].weight
            P = getattr(self, SKEW)[adapter].weight
            x_drop = self.lora_dropout[adapter](x.to(A.dtype))  # cast, then dropout, as PEFT
            if torch.is_grad_enabled():
                residual = recompute(lambda xi, Ai, Pi: orthogonal_forward(xi, W, Ai, Pi),
                                     x_drop, A, P)
            else:  # same arithmetic as orthogonal_forward, with D and W A^T reused
                D, WU = frozen_factors(self, adapter, W, A, P)
                residual = F.linear(F.linear(x_drop, A) @ D.T, WU)
            result = result + residual
        return result.to(result_dtype)

    def get_delta_weight(self, adapter):
        if not is_ortho(self) or adapter not in self.lora_A:
            return original_delta(self, adapter)
        W = self.get_base_layer().weight
        A = self.lora_A[adapter].weight
        P = getattr(self, SKEW)[adapter].weight
        delta = orthogonal_delta(W, A, P)  # W (Q - I), in W's dtype
        if 'active' in recording:
            name = getattr(self, '_ortho_name', None) or f'?{id(self)}'
            if adapter != 'default':
                name += f'[{adapter}]'
            recording[name] = cayley_stats(W, A, P, delta)
        return delta

    def flush_stats():
        recording.pop('active', None)
        modules = dict(recording)
        recording.clear()
        if not modules or not stats_dir:
            return
        os.makedirs(stats_dir, exist_ok=True)
        path = os.path.join(stats_dir, 'orth_stats.jsonl')
        index = 0
        if os.path.exists(path):  # a resumed run keeps numbering
            with open(path) as handle:
                index = sum(1 for line in handle if line.strip())
        record = {'merge_index': index, 'summary': summarize(modules), 'modules': modules}
        with open(path, 'a') as handle:
            handle.write(json.dumps(record) + '\n')

    def merge_and_unload(self, *args, **kwargs):
        for name, module in self.model.named_modules():
            if is_ortho(module):
                module._ortho_name = name
        recording.clear()
        recording['active'] = True
        try:
            result = base_merge_and_unload(self, *args, **kwargs)
        except BaseException:
            recording.clear()
            raise
        flush_stats()
        return result

    LoraLayer.update_layer = update_layer
    LoraLayer.set_adapter = set_adapter
    LoraLayer.delete_adapter = delete_adapter
    LoraLinear.forward = forward
    LoraLinear.get_delta_weight = get_delta_weight
    LoraModel.merge_and_unload = merge_and_unload
    print('[ortho] installed orthogonal (low-rank Cayley) PEFT bridge', flush=True)


def uninstall():
    """Restore PEFT exactly (used by the tests)."""
    if not _ORIGINALS:
        return
    from peft.tuners.lora import LoraModel
    from peft.tuners.lora.layer import LoraLayer, Linear as LoraLinear
    targets = {'update_layer': LoraLayer, 'set_adapter': LoraLayer,
               'delete_adapter': LoraLayer, 'forward': LoraLinear,
               'get_delta_weight': LoraLinear, 'merge_and_unload': LoraModel}
    for name, cls in targets.items():
        original = _ORIGINALS[name]
        if original is None:  # was inherited: drop our override
            if name in cls.__dict__:
                delattr(cls, name)
        else:
            setattr(cls, name, original)
    _ORIGINALS.clear()
