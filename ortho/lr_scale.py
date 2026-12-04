#!/usr/bin/env python3
# Reproduce: python -m ortho.lr_scale   (CPU, ~1 min)
"""Relative update ||dW||/||W|| after 10 AdamW steps: additive LoRA vs orthogonal, same LR.
One 1024x1024 layer (Qwen-like weight scale 0.02), PEFT's init (A kaiming-uniform a=sqrt(5),
B=0, P=0), rho=alpha/r=2, a regression target that needs a rank-8 change of the layer."""
import math, sys, torch
from pathlib import Path
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from adapter_ops.operators import orthogonal_delta
torch.manual_seed(0)
n = m = 1024; r = 8; T = 10
W = torch.randn(m, n) * 0.02
U, V = torch.randn(m, r), torch.randn(r, n)
target = W + 0.02 * (U @ V) / math.sqrt(n) * 3          # a ~ sizeable rank-8 change
X = torch.randn(256, n)
Y = X @ target.T
def run(op, lr):
    torch.manual_seed(1)
    A = torch.empty(r, n); torch.nn.init.kaiming_uniform_(A, a=math.sqrt(5)); A.requires_grad_()
    B = torch.zeros(m, r, requires_grad=True); P = torch.zeros(r, r, requires_grad=True)
    params = [A, B] if op == 'add' else [A, P]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    for _ in range(T):
        dW = 2.0 * B @ A if op == 'add' else orthogonal_delta(W, A, P)
        loss = F.mse_loss(X @ (W + dW).T, Y)
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        dW = 2.0 * B @ A if op == 'add' else orthogonal_delta(W, A, P)
        loss = F.mse_loss(X @ (W + dW).T, Y).item()
    return (dW.norm() / W.norm()).item(), loss
base = F.mse_loss(X @ W.T, Y).item()
print(f'loss with no update: {base:.3e}')
for lr in (5e-4, 1e-3, 3e-3, 1e-2, 3e-2):
    ra, la = run('add', lr); ro, lo = run('orth', lr)
    print(f'lr {lr:g}: additive |dW|/|W| {ra:.2e} loss {la/base:.3f} | orthogonal |dW|/|W| {ro:.2e} loss {lo/base:.3f} | ratio {ra/ro:5.1f}x')
