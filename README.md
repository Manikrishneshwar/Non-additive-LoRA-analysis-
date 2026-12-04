# ComposeCL Weight-Update Research

> **Project spec:** [docs/PROJECT_SPEC.md](docs/PROJECT_SPEC.md) is the single source of truth for scope, operators, comparison protocol, backbones, compute and status. This README is the how-to-run companion.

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

This repo defaults to short 10-task **development runs**, and we use `Qwen/Qwen3-1.7B`. Those cannot be equated with the paper's 100-task published results.

## Setup

```bash
# From this repository root, with access to GitHub and Hugging Face:
bash scripts/bootstrap_upstream.sh
# Prefer Python 3.11 / a CUDA PyTorch wheel appropriate to the cluster.
python -m pip install -r third_party/compose-cl/requirements.txt
python -m pip install -r requirements-dev.txt
python -m pytest tests -q   # not bare `pytest -q`: it also collects third_party/, where one upstream test fails on the pinned commit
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

## Running on the CLSP grid (Slurm)

Verified on `login2`: Slurm (`sbatch`), partition `gpu-a100`, account `a100acct`. Create the
`composecl` conda env (see the header of `slurm/run_operator.sbatch`), prefetch the model on the
login node (`HF_HOME`), then plan and submit from the repo root:

```bash
mkdir -p logs
python scripts/make_grid.py --tier smoke                    # prints sbatch command + estimate
python scripts/make_grid.py --tier lean --budget 4          # warns if it will not fit 4 A100-hours
python scripts/make_grid.py --tier minimum --skip-done --submit
python scripts/route_report.py runs/symbol_qa/si_sd_replay/sparse/r8_all_g2k1/seed_41
```

Tiers: `smoke` (1 job), `parity` (sparse with every group active must reproduce additive r=8),
`lean` (~4 A100-hour allotment), `minimum`, `target`. The default horizon is 5 tasks.
`--scale tiny` uses 5 tasks x 6 items = **30 items per dataset** (a stratified subset from
`scripts/make_subset.py`, identical for every method and seed) with 2 seeds, and
`--datasets all` covers Symbol-QA, LLM-QA and Real-QA:

```bash
python scripts/make_grid.py --tier lean --scale tiny --datasets all --budget 24
```

With 30 items per dataset the evaluation noise is roughly +-9 points at 50% accuracy per
dataset, so treat tiny as a pipeline/sanity scale. Hour figures are **unmeasured
estimates** (~2-3x) until the smoke job reports real per-task times.
Sparse runs write `route_stats.json` beside each task checkpoint (group-selection counts).

## Running on Skipjack (class partition, 20 GB slices)

[Skipjack](https://self-supervised.cs.jhu.edu/fa2026/files/readings/skipjack-gpu.html) gives each
job one A100 MIG `2g.20gb` slice: about 20 GB of GPU memory and part of the card's compute (we
assume about 3.5x slower than a full A100; measure it), with jobs capped at 4 hours. The course
page does not state quotas, disk limits, compute-node internet or the driver, so check those on the
login node first (`login.arch.jhu.edu`, browser MFA).

```bash
python scripts/make_grid.py --tier smoke --platform skipjack          # print; add --submit
python scripts/peak_memory.py runs --limit-mb 20000 --newest 2         # did the run fit 20 GB?
```

`slurm/run_skipjack.sbatch` requests partition `interactive_gpu` with `--gres=gpu:2g.20gb:1`; set
`ENV_ACTIVATE` to your environment's activate command and `HF_HOME` to a prefetched model cache.

**Backbone (decision: Qwen3-1.7B only, see docs/PROJECT_SPEC.md section 8).** Pass `--model qwen3-1.7b`
to `make_grid.py` and `cost_table.py` (their default is still the paper's Qwen3-4B); `--model qwen3-4b`
or `qwen3-0.6b` plans the same grid on another backbone, and `python scripts/model_table.py`
compares size, LoRA parameters, memory fit and plan cost. The Real-QA stream was filtered against Qwen3-4B-Base and is
not re-filtered for other models, and upstream's per-dataset replay settings were tuned for 4B.

**Memory.** Multiplicative, polynomial, moment-gated and orthogonal no longer keep a weight-sized
update for backward: polynomial and moment-gated use exact factored forms, and multiplicative and
orthogonal recompute the branch in the backward pass. Measured on Qwen3-4B's real matrix shapes at
a 320-token batch, autograd's stored bytes drop from 14.7 GiB to about 1.2 GiB (polynomial 1.9).
That does not make a run fit by itself: the 8 GB model, activations, logits and replay share the
same 20 GB, which only `peak_memory.py` after a real run can confirm.

**Measured limits (Dec 2026).** Two things shape every Skipjack plan:

- **One job at a time.** `interactive_gpu_qos` allows one job per user, queued or running
  (`QOSMaxSubmitJobPerUserLimit`); the full-GPU partitions (`a100`, `l40s`, `h100`, ...) deny the
  `class` QOS. So write a queue and run it inside one job: `make_grid.py ... --queue FILE`, then
  `sbatch slurm/run_queue_skipjack.sbatch FILE`. The runner goes through the file in order, skips
  runs that already have `results.json`, starts nothing with under 40 min left
  (`QUEUE_RESERVE_MIN`), and prints whether to resubmit. Resubmit the same command until it says
  every run is done; a run that was cut off resumes from its last finished task.
- **Anchored runs need gradient accumulation.** On Qwen3-1.7B a plain run (`vanilla`, `merge`)
  peaks at about 5 GB, but the first anchored step (task and replay forwards, full-vocabulary
  distillation of ~384-token replay samples) ran out of memory at 19.5 GB. `--micro-batch 4`
  (`run_experiment.py`; `MICRO_BATCH=4` for the sbatch scripts; `--anchored-micro-batch 4` in
  `make_grid.py`, which leaves plain jobs at batch 8) runs each optimizer step as 2 forward passes
  of 4 with upstream's `--grad_accum 2`: the same 8 sequences, the same optimizer steps, about half
  the activation memory. These runs get a `_ub4` directory and `micro_batch` in `manifest.json`;
  compare an operator only with a control that used the same setting. The moment tracker updates
  once per optimizer step, so accumulation does not change its clock.
- **Real times (tiny scale):** a 5-task `merge` run takes about 1.5 min; an anchored run is
  dominated by replay generation, about 5.5 min for every task after the first (300 samples).

**The stratified dataset.** The 30-item-per-dataset report subsets and the dev subsets used for
learning-rate tuning are committed under [`data_subsets/`](data_subsets/README.md); everyone runs on
those exact items.

## Update-operator definitions

Let `M = BA`, `W` be the task-entry frozen weight matrix, and `rho=alpha/r`.

| `--operator` | Weight update | State of integration |
|---|---|---|
| `additive` | `W + rho M` | Official unchanged LoRA |
| `hadamard` | `W + rho (W ⊙ M)` | Prototype PEFT forward + merged delta |
| `polynomial` | `W + rho M + λ(rho M)²` (elementwise square) | Prototype PEFT forward + merge |
| `orthogonal` | `W Q`, `Q=(I-S)(I+S)^-1`, `S=Aᵀ(P-Pᵀ)A` | Prototype low-rank Cayley; **merged allocation only** |
| `moment` | `W + rho B diag(g_t) A`, g_t from running component-magnitude variance | Prototype within-task moment gate; **merged allocation only** |
| `sparse` | `W + rho B diag(mask(x)) A`, Top-k rank groups per token | Prototype activation-norm router; **shared allocation only** |
| `norm_preserving` | Row-normalize `W+rho M` to original row norms | Optional prototype; not one of the five primary ideas |

Notes: `sparse` is a **routing baseline**, not the reward-aware router previously discussed. `orthogonal` is a constrained matrix transformation whose trainable-parameter count differs from a conventional rank-r LoRA. All methods require matched *measured* parameters, compute, and task exposure to make defensible claims. For nonlinear Hadamard and polynomial operators, dense weight corrections can make them far slower than standard LoRA; benchmark before scaling.

## Moment-gated runs

`moment` is merged-only. Each task gets a fresh adapter, so gate statistics start over every
task, and the gates in force at the end of a task are baked into that task's merged weights.
Evaluation loads the merged model and needs no gate state.

- **One tracker update per optimizer step.** Upstream's anchored loop runs two student forwards
  per step (task batch and replay batch), and `merge` runs one. The bridge samples a component's
  strength only when the optimizer has changed `A` or `B` (their version counters), so `merge` and
  `si_sd_replay_merge` use the same gate clock. Eval-mode forwards and frozen adapters (the
  distillation and replay teachers) never update.
- **Gate log.** Every merge appends one line to `checkpoints/gate_stats.jsonl`: the gates baked
  into that task, the strength statistics, and the number of tracker updates. That number should
  equal the task's optimizer steps; check it on the first GPU run.
  `python scripts/gate_report.py <run_dir>` summarizes it per task.
- **Known behaviour.** B starts at zero, so every component is still growing during a task and the
  spec's gates sit well below 1 (roughly 0.3 to 0.6 over a 10-step tiny task). The plain gates
  then partly act as a smaller learning rate, which is one reason the operator gets its own
  learning-rate sweep.
- **Gate settings** (defaults are the spec's): `--moment-beta 0.95`, `--moment-penalty 0.5`,
  `--moment-floor 0.05`, and `--moment-normalize` (ablation: gates rescaled to average 1, so they
  move weight between components rather than shrink all of them). Non-default settings get their
  own run directory (`_mb`, `_mp`, `_mf`, `_mnorm`) and are recorded in `manifest.json`. The planner
  runs the spec's settings only; run ablations with `run_experiment.py` directly.

Training sequence on Qwen3-1.7B-Base (rank 8, `alpha = 16`, all seven projections, tiny subsets):

```bash
# 1. smoke on Skipjack: anchored merged moment run, 2 tasks, accumulated 2 x 4 (memory, gate log)
mkdir -p logs && sbatch -J moment-smoke --export=ALL,DATASET=symbol_qa,METHOD=si_sd_replay_merge,OPERATOR=moment,RANK=8,N_TASKS=2,SEED=41,ITEMS_PER_TASK=6,MICRO_BATCH=4,MODEL=Qwen/Qwen3-1.7B-Base,PRUNE_CHECKPOINTS=1 slurm/run_skipjack.sbatch
# 2. learning rates on dev tasks 50-54: moment and the merged base, both merged settings (24 runs)
python scripts/make_grid.py --tier lr_merged --scale tiny --datasets all --platform skipjack --model qwen3-1.7b --anchored-micro-batch 4 --queue queues/lr_merged.txt
sbatch slurm/run_queue_skipjack.sbatch queues/lr_merged.txt     # repeat until it reports all runs done
python scripts/pick_lr.py runs --methods merge si_sd_replay_merge
# 3. main runs (12), with the chosen rate; the comparison is add_r8 merged (same micro-batch setting)
python scripts/make_grid.py --tier moment --scale tiny --datasets all --platform skipjack --model qwen3-1.7b --anchored-micro-batch 4 --lrs <rate> --queue queues/moment.txt
sbatch slurm/run_queue_skipjack.sbatch queues/moment.txt
# 4. gate behaviour per task
python scripts/gate_report.py runs/symbol_qa/si_sd_replay_merge/moment/r8_all_qwen3-1.7b-base_T5_n6/seed_41
```

## Which baselines to compare?

1. **Same allocation, no anchors**: `vanilla` vs your variant's shared-LoRA condition, or `merge` vs a merge-compatible variant.
2. **Same allocation, identical anchors**: `si_sd_replay` shared or `si_sd_replay_merge` merged, with the operator as the only experimental change.
3. **Best paper-wide reference**: official `si_sd_replay_merge` at 100 tasks, r=32, seed 41/42/43. Do not substitute the paper's aggregate 34.9% for a locally reproduced seed.
4. **Rank study**: 1,2,4,8 at fixed anchors and placement (capped at 8; the paper's r=32 is not run); report trainable params and FLOPs, not rank alone. Match each operator on the axis it changes: sparse against dense r=1,2,4 (active rank), orthogonal against merged additive r=4 (parameters). With ranks capped at 8, a win for multiplicative or polynomial cannot be separated from the extra update rank they get from the same parameters; report their realized rank.
5. **Layer study**: attention-only, MLP-only, and all; equal-parameter ablation is important.

Run the paper's original author baselines separately, then the experimental operators. The official strongest result also includes replay costs and task merging; those costs belong in end-to-end comparisons.

## Evaluation and analysis

The wrapper uses upstream `evaluate.py`, which writes:
`runs/<dataset>/<method>/<operator>/r<rank>_<placement>_T<tasks>[_n<items>][_g<group>k<topk>][_mb.._mp.._mf.._mnorm][_ub<micro>][_lr<lr>]/seed_<seed>/results/seed_<seed>/results.json` (the suffix keeps runs with different horizons, item counts, sparse settings, moment-gate settings, micro-batch sizes or learning rates apart).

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
  gate_report.py             moment-gate behaviour per task (from gate_stats.jsonl)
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
- `moment` uses a within-task running statistic, not a novel optimizer; its statistics are intentionally not persisted across tasks in the merged allocation. See [Moment-gated runs](#moment-gated-runs) for how its gates update and how to train it.
- `orthogonal` uses A and a small skew parameter P; it is **not** a PEFT OFT implementation, and parameter matching needs explicit accounting.
- `sparse` routes every token independently from its own activation (causal; the same in teacher-forced training, prefill and KV-cached decoding), so it cannot be merged into one static dense W. Compare with shared-LoRA baselines with the same anchors. The hard top-k mask is not differentiable and has no load balancing, so a few groups can dominate; log per-group selection rates before interpreting results. It still computes the full adapter matmul, so active-compute savings must be reported as theoretical FLOPs, not wall-clock.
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
