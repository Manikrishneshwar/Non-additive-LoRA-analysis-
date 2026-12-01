"""Experimental PEFT bridge for the official ComposeCL code.

Intended for PEFT 0.19.1, native torch.nn.Linear Qwen3 projections, BF16.
Installed at interpreter startup by hooks/sitecustomize.py.  This preserves
upstream train.py/evaluate.py and thus the paper's anchor/merge logic.

Non-standard operators have not been GPU-validated in the published pipeline.
The bridge is deliberately version-guarded and refuses unsupported merges.
"""
from __future__ import annotations
import os
from types import MethodType

from .operators import (
    adapter_delta, orthogonal_delta, orthogonal_low_rank_core,
    sparse_forward, MomentTracker, SUPPORTED,
)


def install():
    op = os.environ.get("COMPOSE_LORA_OPERATOR", "additive").lower()
    if op not in SUPPORTED:
        raise RuntimeError(f"Unknown COMPOSE_LORA_OPERATOR={op!r}")
    if op == "additive":
        return
    import torch
    from torch.nn import functional as F
    import peft
    from peft.tuners.lora.layer import Linear as PeftLoraLinear

    if getattr(peft, "__version__", "") != "0.19.1":
        raise RuntimeError("PEFT 0.19.1 required by experimental bridge; found "
                           + str(getattr(peft, "__version__", "unknown")))
    if getattr(PeftLoraLinear, "_compose_op_patched", False):
        return

    original_forward = PeftLoraLinear.forward
    original_delta = PeftLoraLinear.get_delta_weight
    original_get_peft_model = peft.get_peft_model
    polynomial_lambda = float(os.environ.get("COMPOSE_POLY_LAMBDA", "0.25"))
    group_size = int(os.environ.get("COMPOSE_GROUP_SIZE", "2"))
    top_k = int(os.environ.get("COMPOSE_TOP_K", "1"))

    def attach_extras(model):
        if op != "orthogonal":
            return model
        for layer in model.modules():
            if not isinstance(layer, PeftLoraLinear):
                continue
            if not isinstance(layer.get_base_layer(), torch.nn.Linear):
                raise RuntimeError("orthogonal bridge supports nn.Linear only")
            # The A factor forms a low-rank skew generator. B is unused.
            for adapter in layer.lora_A:
                layer.lora_B[adapter].weight.requires_grad_(False)
                name = "compose_skew_" + adapter
                if not hasattr(layer, name):
                    a = layer.lora_A[adapter].weight
                    layer.register_parameter(name, torch.nn.Parameter(
                        torch.zeros(a.shape[0], a.shape[0], device=a.device,
                                    dtype=a.dtype)))
        return model

    def get_delta_weight(self, adapter):
        if not isinstance(self.get_base_layer(), torch.nn.Linear):
            raise RuntimeError("custom bridge supports nn.Linear only")
        if adapter not in self.lora_A:
            return original_delta(self, adapter)
        A = self.lora_A[adapter].weight
        B = self.lora_B[adapter].weight
        W = self.get_base_layer().weight
        scale = self.scaling[adapter]
        if op == "orthogonal":
            P = getattr(self, "compose_skew_" + adapter)
            return orthogonal_delta(W, A, P)
        if op == "sparse":
            raise RuntimeError("Input-dependent sparse operator cannot be merged into static weights")
        if op == "moment":
            tracker = getattr(self, "_compose_tracker_"+adapter, None)
            gate = tracker.gates().to(A.dtype) if tracker else torch.ones(A.shape[0],device=A.device,dtype=A.dtype)
            return adapter_delta(W,A,B,scale,op,moment_gate=gate)
        return adapter_delta(W,A,B,scale,op,polynomial_lambda=polynomial_lambda)

    def custom_forward(self, x, *args, **kwargs):
        if self.disable_adapters or self.merged:
            return original_forward(self, x, *args, **kwargs)
        if not isinstance(self.get_base_layer(), torch.nn.Linear):
            raise RuntimeError("custom bridge supports nn.Linear only")
        result = self.base_layer(x, *args, **kwargs)
        for adapter in self.active_adapters:
            if adapter not in self.lora_A:
                continue
            A = self.lora_A[adapter].weight
            B = self.lora_B[adapter].weight
            x_drop = self.lora_dropout[adapter](x).to(A.dtype)
            scale = self.scaling[adapter]
            if op == "sparse":
                z = F.linear(x_drop, A)
                residual, _ = sparse_forward(z, B, group_size=group_size,
                                             top_k=top_k, scale=scale)
            elif op == "orthogonal":
                P = getattr(self, "compose_skew_" + adapter)
                D = orthogonal_low_rank_core(A, P).to(A.dtype)
                WU = self.get_base_layer().weight.to(A.dtype) @ A.T
                z = F.linear(x_drop, A)
                residual = (z @ D.T) @ WU.T
            else:
                if op == "moment":
                    name = "_compose_tracker_" + adapter
                    tracker = getattr(self, name, None)
                    if tracker is None:
                        tracker = MomentTracker(A.shape[0],device=A.device)
                        setattr(self, name, tracker)
                    if self.training:
                        tracker.update(A, B)
                    gate = tracker.gates().to(A.dtype)
                    delta = adapter_delta(self.get_base_layer().weight.to(A.dtype),
                                          A, B, scale, op, moment_gate=gate)
                else:
                    delta = adapter_delta(self.get_base_layer().weight.to(A.dtype),
                                          A, B, scale, op, polynomial_lambda=polynomial_lambda)
                residual = F.linear(x_drop, delta)
            result = result + residual.to(result.dtype)
        return result

    def patched_get_peft_model(*args, **kwargs):
        return attach_extras(original_get_peft_model(*args, **kwargs))

    PeftLoraLinear.forward = custom_forward
    PeftLoraLinear.get_delta_weight = get_delta_weight
    PeftLoraLinear._compose_op_patched = True
    peft.get_peft_model = patched_get_peft_model
    print(f"[compose-cl-extension] Installed experimental PEFT operator: {op}", flush=True)
