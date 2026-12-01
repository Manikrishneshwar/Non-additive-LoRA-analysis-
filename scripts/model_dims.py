"""Architecture of the Qwen3 base models we can train, and what it implies.

Dimensions are copied from each model's config.json on Hugging Face (checked Dec 2026;
all three tie input and output embeddings). Everything derived here is arithmetic on
those numbers except the two ``relative_*`` functions and ``rough_peak_gib``, which are
guesses to be replaced by measurements (scripts/peak_memory.py, train_timing.json).
"""
from __future__ import annotations

MODEL_DIMS = {
    'qwen3-4b': dict(hf='Qwen/Qwen3-4B-Base', hidden=2560, inter=9728, layers=36,
                     heads=32, kv_heads=8, head_dim=128, vocab=151936),
    'qwen3-1.7b': dict(hf='Qwen/Qwen3-1.7B-Base', hidden=2048, inter=6144, layers=28,
                       heads=16, kv_heads=8, head_dim=128, vocab=151936),
    'qwen3-0.6b': dict(hf='Qwen/Qwen3-0.6B-Base', hidden=1024, inter=3072, layers=28,
                       heads=16, kv_heads=8, head_dim=128, vocab=151936),
}
DEFAULT_MODEL_KEY = 'qwen3-4b'
GIB = 2 ** 30


def matrices(model):
    """(in_features, out_features) of the seven LoRA target projections in one layer."""
    d = MODEL_DIMS[model]
    h, inter = d['hidden'], d['inter']
    q, kv = d['heads'] * d['head_dim'], d['kv_heads'] * d['head_dim']
    return {'q': (h, q), 'k': (h, kv), 'v': (h, kv), 'o': (q, h),
            'gate': (h, inter), 'up': (h, inter), 'down': (inter, h)}


def nonembedding_params(model):
    return MODEL_DIMS[model]['layers'] * sum(i * o for i, o in matrices(model).values())


def total_params(model):
    d = MODEL_DIMS[model]
    return nonembedding_params(model) + d['vocab'] * d['hidden']  # tied embeddings


def weights_gib(model):
    """bf16 weights."""
    return total_params(model) * 2 / GIB


def lora_params(model, rank):
    """Trainable parameters of rank-r LoRA (additive, multiplicative, polynomial, moment, sparse)."""
    return MODEL_DIMS[model]['layers'] * sum(rank * (i + o) for i, o in matrices(model).values())


def orthogonal_params(model, rank):
    """A (rank x in) plus the r x r skew generator, per target; B is unused."""
    return MODEL_DIMS[model]['layers'] * sum(rank * i + rank * rank
                                             for i, _ in matrices(model).values())


def dense_update_gib(model):
    """fp32 dense update of every target matrix: what the old dense route kept for backward."""
    return MODEL_DIMS[model]['layers'] * sum(i * o for i, o in matrices(model).values()) * 4 / GIB


def max_full_rank(model):
    """Largest rank a multiplicative (hadamard) update can reach in any one matrix:
    min(in, out), taken over the seven targets, largest of them."""
    return max(min(i, o) for i, o in matrices(model).values())


def relative_speed(model):
    """Training and decoding time relative to Qwen3-4B. GUESS: half the time follows
    layer count (kernel launches), half follows non-embedding parameters (matmuls)."""
    ref, d = MODEL_DIMS[DEFAULT_MODEL_KEY], MODEL_DIMS[model]
    return 0.5 * d['layers'] / ref['layers'] + 0.5 * (nonembedding_params(model)
                                                      / nonembedding_params(DEFAULT_MODEL_KEY))


def relative_load(model):
    """Model load and checkpoint-save time relative to Qwen3-4B: proportional to bytes."""
    return total_params(model) / total_params(DEFAULT_MODEL_KEY)


def activation_mib_per_token(model):
    """ROUGH bytes autograd keeps per token: per layer about 2 B x (6 h + 4 intermediate),
    plus the fp32 logits and their softmax copies (about 3 x vocab x 4 B), which no
    layer count reduces."""
    d = MODEL_DIMS[model]
    layers = d['layers'] * 2 * (6 * d['hidden'] + 4 * d['inter'])
    logits = d['vocab'] * 4 * 3
    return (layers + logits) / 2 ** 20


def rough_peak_gib(model, tokens):
    """ROUGH peak GPU memory for a training batch of ``tokens`` tokens (batch x padded length):
    bf16 weights + activations and logits + 0.5 GiB for adapters, optimizer and the teacher.
    Replay and distillation add a second forward on top; measure with peak_memory.py."""
    return weights_gib(model) + tokens * activation_mib_per_token(model) / 1024 + 0.5
