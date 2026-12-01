"""Experimental PEFT bridge for the official ComposeCL code.

Intended for PEFT 0.19.1, native torch.nn.Linear Qwen3 projections, BF16.
Installed at interpreter startup by hooks/sitecustomize.py.  This preserves
upstream train.py/evaluate.py and thus the paper's anchor/merge logic.

Non-standard operators have not been GPU-validated in the published pipeline.
The bridge is deliberately version-guarded and refuses unsupported merges.
"""
from __future__ import annotations
import json
import os
from types import MethodType

from .operators import (
    adapter_delta, orthogonal_delta, orthogonal_forward, polynomial_forward,
    moment_forward, sparse_forward, MomentTracker, SUPPORTED,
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

    from torch.utils.checkpoint import checkpoint

    def recompute(fn, *tensors):
        """Run a branch that builds a weight-sized temporary without keeping it.

        Under grad the branch is recomputed in the backward pass, so only its
        small inputs are stored (a 20 GB GPU cannot hold 252 dense updates).
        """
        if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
            return checkpoint(fn, *tensors, use_reentrant=False)
        return fn(*tensors)

    # Sparse routing diagnostics: how often each rank group is picked, per
    # module, over training forwards of the student adapter. Written next to
    # each task's checkpoint (route_stats.json) and reset, so drift/collapse
    # across tasks is visible. Padding tokens are counted (the layer cannot see
    # the attention mask). Disable with COMPOSE_ROUTE_STATS=0.
    route_stats = op == "sparse" and os.environ.get("COMPOSE_ROUTE_STATS", "1") != "0"
    route_registry = {}

    def record_routes(name, mask):
        flat = mask.reshape(-1, mask.shape[-1])
        entry = route_registry.get(name)
        if entry is None:
            entry = route_registry[name] = {
                "counts": torch.zeros(flat.shape[-1], device=flat.device),
                "tokens": 0,
            }
        entry["counts"] += flat.sum(0)
        entry["tokens"] += flat.shape[0]

    def flush_route_stats(directory):
        if not route_registry:
            return
        modules = {name: {"counts": entry["counts"].tolist(), "tokens": entry["tokens"]}
                   for name, entry in route_registry.items()}
        route_registry.clear()
        os.makedirs(directory, exist_ok=True)
        with open(os.path.join(directory, "route_stats.json"), "w") as handle:
            json.dump({"group_size": group_size, "top_k": top_k, "modules": modules}, handle)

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
        torch_result_dtype = result.dtype  # PEFT adds in promoted precision, casts once at the end
        for adapter in self.active_adapters:
            if adapter not in self.lora_A:
                continue
            A = self.lora_A[adapter].weight
            B = self.lora_B[adapter].weight
            x_drop = self.lora_dropout[adapter](x.to(A.dtype))  # cast, then dropout, as PEFT does
            scale = self.scaling[adapter]
            if op == "sparse":
                z = F.linear(x_drop, A)
                residual, mask = sparse_forward(z, B, group_size=group_size,
                                                top_k=top_k, scale=scale)
                if route_stats and self.training and adapter == "default":
                    record_routes(getattr(self, "_compose_name", "?"), mask)
            elif op == "orthogonal":
                P = getattr(self, "compose_skew_" + adapter)
                W = self.get_base_layer().weight
                residual = recompute(lambda xi, Ai, Pi: orthogonal_forward(xi, W, Ai, Pi),
                                     x_drop, A, P)
            elif op == "moment":
                name = "_compose_tracker_" + adapter
                tracker = getattr(self, name, None)
                if tracker is None:
                    tracker = MomentTracker(A.shape[0], device=A.device)
                    setattr(self, name, tracker)
                if self.training:
                    tracker.update(A, B)
                residual = moment_forward(x_drop, A, B, tracker.gates().to(A.dtype), scale)
            elif op == "polynomial":
                residual = polynomial_forward(x_drop, A, B, scale, polynomial_lambda)
            else:  # hadamard, norm_preserving: dense update, recomputed in backward
                W = self.get_base_layer().weight
                residual = recompute(
                    lambda xi, Ai, Bi: F.linear(
                        xi, adapter_delta(W.to(Ai.dtype), Ai, Bi, scale, op)),
                    x_drop, A, B)
            result = result + residual
        return result.to(torch_result_dtype)

    def patched_get_peft_model(*args, **kwargs):
        model = attach_extras(original_get_peft_model(*args, **kwargs))
        if route_stats:
            for module_name, module in model.named_modules():
                if isinstance(module, PeftLoraLinear):
                    module._compose_name = module_name
        return model

    original_save = peft.PeftModel.save_pretrained

    def save_pretrained_with_routes(self, save_directory, *args, **kwargs):
        result = original_save(self, save_directory, *args, **kwargs)
        if route_stats:
            flush_route_stats(str(save_directory))
        return result

    PeftLoraLinear.forward = custom_forward
    PeftLoraLinear.get_delta_weight = get_delta_weight
    PeftLoraLinear._compose_op_patched = True
    peft.get_peft_model = patched_get_peft_model
    peft.PeftModel.save_pretrained = save_pretrained_with_routes
    print(f"[compose-cl-extension] Installed experimental PEFT operator: {op}", flush=True)
