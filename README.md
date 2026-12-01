# ComposeCL Weight-Update Research

**Paper-based continual SFT benchmark for experimental LoRA operators.** This replaces the previous AIME 2025 project scaffold. We build directly on the official [ComposeCL](https://github.com/cozheyuanzhangde/compose-cl) implementation for Zhang et al., *Continual Learning Mechanisms Compose for Long-Horizon Memorization* ([arXiv:2609.06986](https://arxiv.org/abs/2609.06986)).

This is an **extension layer**, not an independent reproduction of the 47-page paper. It does **not** vendor or modify the authors' source. The upstream repository is downloaded and pinned at setup. The canonical paper experiments remain available unmodified.

> **Status:** Pure-operator CPU tests are included. The baseline commands correspond to the paper's published runner. The PEFT bridge for non-additive operators is a **research prototype** and has not been validated through end-to-end Qwen3-4B GPU training. Run smoke tests before treating variant results as valid. No new experiments/results are included in this archive.

## What the paper actually studies

- Backbone: `Qwen/Qwen3-4B-Base`, **not a 9B model**.
- 100 sequential QA tasks, with no prior raw task examples retained and no task identifier at inference.
- Dataset collections: Symbol-QA, LLM-QA, Real-QA. Released task files come from the official upstream repository; [dataset mirror/card](https://huggingface.co/datasets/cozzyde/long-horizon-memorization).
- Memorization retention on **the same associations seen during training**, *not* held-out generalization to unseen questions.
- Anchors: generative replay (data), previous-state self-distillation (function), SI/online EWC (weight).
- Allocation rules: shared LoRA versus per-task merged LoRA, plus O-LoRA/OSRM comparisons.

### Published training configuration

| Setting | Value |
|---|---|
| Base model | `Qwen/Qwen3-4B-Base` |
| Tasks | 100 sequential tasks |
| Epochs/task | 10 |
| Mini-batch | 8; gradient accumulation 1 |
| Sequence length | 384 |
| AdamW | LR 0.0005, decay 0.01, clip 1.0 |
| Warmup | 5% each task, then constant LR |
| LoRA | r=32, alpha=64, dropout=0.05 |
| Projections | `q,k,v,o,gate,up,down` |
| Official reference method | `si_sd_replay_merge` (strong across all three datasets) |

This repo defaults to short 10-task **development runs**. and we use `Qwen/Qwen3-1.7B` Those cannot be equated with the paper's 100-task published results.

## Setup

```bash
# From this repository root, with access to GitHub and Hugging Face:
bash scripts/bootstrap_upstream.sh
# Prefer Python 3.11 / a CUDA PyTorch wheel appropriate to the cluster.
python -m pip install -r third_party/compose-cl/requirements.txt
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

`bootstrap_upstream.sh` pins upstream revision `6139ba35d8fe14a21a0a7ec8ebfa15e0ddd3df30` (current at preparation time). You can update the pin deliberately after checking compatibility; the experimental PEFT bridge is pinned to `peft==0.19.1`. Upstream and model downloads may need to occur outside outbound-restricted HPC nodes. Use a populated `HF_HOME` or a local copy of the upstream source.

## Exact paper baseline (unchanged upstream)

```bash
cd third_party/compose-cl
python -m experiments.run_final \
  --dataset symbol_qa --method si_sd_replay_merge --seed 41 --dry-run
# Remove --dry-run to launch a paper-scale 100-task run.
```

The upstream README describes the full final suite and factorial analysis. **Use this unchanged method to validate the paper baseline before interpreting modifications.** Its final experiments run all 100 tasks.

## Our short task-horizon experiments

```bash
# Preflight: requires upstream clone, but no GPU.
python scripts/run_experiment.py \
  --dataset symbol_qa --method vanilla --operator additive \
  --rank 8 --n-tasks 10 --dry-run

# Short vanilla additive baseline.
python scripts/run_experiment.py \
  --dataset symbol_qa --method vanilla --operator additive \
  --rank 8 --n-tasks 10

# Compare same anchor stack under per-task merge (prototype).
python scripts/run_experiment.py \
  --dataset symbol_qa --method si_sd_replay_merge \
  --operator hadamard --rank 8 --n-tasks 10

# Compare sparse input-dependent selection under *shared* allocation.
python scripts/run_experiment.py \
  --dataset symbol_qa --method si_sd_replay \
  --operator sparse --rank 8 --group-size 2 --top-k 1 --n-tasks 10
```

Each run records its method and operator in a `manifest.json`; training and evaluation outputs use separate run paths. `--stage train` and `--stage evaluate` allow re-running evaluation independently. For shared sparse selection, **the same operator environment must be present at evaluation**; the wrapper ensures this. Do not use `merge` with sparse top-k.

## Update-operator definitions

Let `M = BA`, `W` be the task-entry frozen weight matrix, and `rho=alpha/r`.

| `--operator` | Weight update | State of integration |
|---|---|---|
| `additive` | `W + rho M` | Official unchanged LoRA |
| `hadamard` | `W + rho (W ⊙ M)` | Prototype PEFT forward + merged delta |
| `polynomial` | `W + rho M + λ(rho M)²` (elementwise square) | Prototype PEFT forward + merge |
| `orthogonal` | `W Q`, `Q=(I-S)(I+S)^-1`, `S=Aᵀ(P-Pᵀ)A` | Prototype low-rank Cayley; **merged allocation only** |
| `moment` | `W + rho B diag(g_t) A`, g_t from running component-magnitude variance | Prototype within-task moment gate; **merged allocation only** |
| `sparse` | `W + rho B diag(mask(x)) A`, Top-k rank groups per sequence | Prototype activation-norm router; **shared allocation only** |
| `norm_preserving` | Row-normalize `W+rho M` to original row norms | Optional prototype; not one of the five primary ideas |

Notes: `sparse` is a **routing baseline**, not the reward-aware router previously discussed. `orthogonal` is a constrained matrix transformation whose trainable-parameter count differs from a conventional rank-r LoRA. All methods require matched *measured* parameters, compute, and task exposure to make defensible claims. For nonlinear Hadamard and polynomial operators, dense weight corrections can make them far slower than standard LoRA; benchmark before scaling.

## Which baselines to compare?

1. **Same allocation, no anchors**: `vanilla` vs your variant's shared-LoRA condition, or `merge` vs a merge-compatible variant.
2. **Same allocation, identical anchors**: `si_sd_replay` shared or `si_sd_replay_merge` merged, with the operator as the only experimental change.
3. **Best paper-wide reference**: official `si_sd_replay_merge` at 100 tasks, r=32, seed 41/42/43. Do not substitute the paper's aggregate 34.9% for a locally reproduced seed.
4. **Rank study**: 2,4,8,16,32 at fixed anchors and placement; report trainable params and FLOPs, not rank alone.
5. **Layer study**: attention-only, MLP-only, and all; equal-parameter ablation is important.

Run the paper's original author baselines separately, then the experimental operators. The official strongest result also includes replay costs and task merging; those costs belong in end-to-end comparisons.

## Evaluation and analysis

The wrapper uses upstream `evaluate.py`, which writes:
`runs/<dataset>/<method>/<operator>/r<rank>_<placement>/seed_<seed>/results/seed_<seed>/results.json`.

The result includes `accuracy_matrix`, `avg_final_accuracy`, `avg_immediate_accuracy`, and `avg_forgetting` plus timing metadata. Use `scripts/aggregate.py` to collect finished runs:

```bash
python scripts/aggregate.py --root runs --output results/comparison.csv
```

Plot *temporal accuracy matrices*, final retention against task horizon, forgetting, memory half-life, and throughput/GPU-hours. Be precise: 10-task and 100-task final retention are different quantities.

## Repository structure

```text
adapter_ops/
  operators.py               tested PyTorch operator math and compact Cayley algebra
  peft_bridge.py             experimental PEFT 0.19.1 integration
hooks/sitecustomize.py       activates bridge on upstream train/eval processes
scripts/
  bootstrap_upstream.sh      pin official ComposeCL source
  run_experiment.py          task-horizon and method wrapper
  aggregate.py               compare metrics
  decompose.py               exact rank groups, compact rank-truncated SVD
configs/experiments.yaml     shared experimental grid
slurm/run_operator.sbatch    cluster job template
third_party/compose-cl/      cloned official code (excluded from ZIP/git)
  train.py, evaluate.py, core/, data/, experiments/, analysis/, ...
docs/RESEARCH_PLAN.md        research questions and operator controls
tests/                       CPU algebra and configuration tests
runs/                        produced only after actual training (gitignored)
```

## Research validity and known limitations

- This scaffold does **not** claim to reproduce paper results. The official unchanged code is the source of truth.
- The prototype bridge is not a substitute for end-to-end GPU integration tests, especially for bf16, merge/unload, teacher snapshots, resuming, and distributed runs.
- `moment` uses a within-task running statistic, not a novel optimizer; its statistics are intentionally not persisted across tasks in the merged allocation.
- `orthogonal` uses A and a small skew parameter P; it is **not** a PEFT OFT implementation, and parameter matching needs explicit accounting.
- `sparse` is fixed per sequence and cannot be merged into one static dense W. Compare with shared-LoRA baselines with the same anchors.
- Paper QA evaluation measures **memorization**, not unseen-question generalization. General capability retention (GSM8K/MATH/MGSM/MMLU-Redux) is a separate upstream evaluation step.

## Primary references

- Zhang et al. (2026), [paper](https://arxiv.org/abs/2609.06986), [official code](https://github.com/cozheyuanzhangde/compose-cl).
- Hu et al. (2022), [LoRA](https://arxiv.org/abs/2106.09685).
- Lialin et al. (2024), [ReLoRA](https://arxiv.org/abs/2307.05695).
- HiRA (ICLR 2025), multiplicative/Hadamard adaptation.
- PERA (ACL 2026), polynomial adapter parameterizations.
- SMoRA (2025/2026), rank-wise sparse activation.


### Members & Resp

1. Ryan Binder: Hadamard
2. Sathvik Napa: Sparse/Additive
3. Joy Bhalla: Base/Moment-Gated
4. Manikrishneshwar Sasidhar:Orthogonal
5. Uday Yadav: Polynomial