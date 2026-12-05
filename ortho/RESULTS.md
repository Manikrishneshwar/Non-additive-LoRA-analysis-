# Orthogonal LoRA: results (Skipjack, Dec 2026)

**Short answer:** H2 is not supported at this scale. In the plain setting the orthogonal
operator forgets more than additive LoRA. In the anchored setting it forgets less, but only
because it learns less. Per pair it loses to both additive controls on final accuracy in most
runs, including the parameter-matched r = 4. The differences are consistent in direction but
not statistically significant with 6 pairs.

## Setup

| | |
|---|---|
| Model | Qwen3-1.7B-Base, LoRA on all 7 projections of every layer (196 modules) |
| Stream | 5 tasks x 6 items, report tasks 0-4; Symbol-QA, LLM-QA, Real-QA; seeds 41 and 42 |
| Allocation | merged (each task's update folded into the weights, adapter re-initialised) |
| Settings | **plain** `merge` (no anchors); **anchored** `si_sd_replay_merge` (SI + self-distillation + generative replay, micro-batch 4 x 2) |
| Arms | **orth_r8**: `W Q`, Cayley rotation, trains A and P (4.14 M params). **add_r8**: standard LoRA (8.72 M). **add_r4**: parameter-matched additive (4.36 M) |
| Learning rates | chosen per arm and setting on dev tasks 50-54 (seed 41): orth 3e-3 / 3e-3; additive 5e-4 (plain) / 1e-3 (anchored) |
| Pairing | each orthogonal run vs the control with the same dataset, seed, items, tasks, micro-batch and model (6 pairs per comparison) |

Metrics: **final** = mean accuracy on all 5 tasks after the last task; **immediate** = accuracy
on each task right after training on it; **forgetting** = upstream's average drop on earlier
tasks. Retention ratio = final / immediate (share of what was learned that survives).

## Results (report tasks, mean of 6 runs)

### Plain `merge`

| Arm (lr) | Final | Immediate | Forgetting | Retention ratio |
|---|---|---|---|---|
| **orth_r8** (3e-3) | **0.250** | **0.839** | **0.736** | 0.30 |
| add_r8 (5e-4) | 0.422 | 0.889 | 0.583 | 0.47 |
| add_r4 (5e-4) | 0.361 | 0.611 | 0.312 | 0.59 |

Paired, orth minus control (wins / ties / losses for orthogonal; lower forgetting is better):

| | Final | Immediate | Forgetting |
|---|---|---|---|
| vs add_r8 | -0.172 (0/4/2) | -0.050 (1/2/3) | +0.153 |
| vs add_r4 | -0.111 (2/1/3) | +0.228 (4/1/1) | +0.424 (orth higher in 6/6) |

Per dataset, final accuracy (orth vs add_r8 vs add_r4, seeds 41 / 42):

| Dataset | orth_r8 | add_r8 | add_r4 |
|---|---|---|---|
| Symbol-QA | 0.200 / 0.200 | 0.200 / 0.200 | 0.167 / 0.100 |
| LLM-QA | 0.200 / 0.200 | 0.200 / 0.200 | 0.200 / 0.233 |
| Real-QA | 0.333 / 0.367 | 0.900 / 0.833 | 0.733 / 0.733 |

### Anchored `si_sd_replay_merge`

| Arm (lr) | Final | Immediate | Forgetting | Retention ratio |
|---|---|---|---|---|
| **orth_r8** (3e-3) | **0.322** | **0.439** | **0.146** | 0.73 |
| add_r8 (1e-3) | 0.483 | 0.689 | 0.264 | 0.70 |
| add_r4 (1e-3) | 0.394 | 0.489 | 0.181 | 0.81 |

Paired, orth minus control:

| | Final | Immediate | Forgetting |
|---|---|---|---|
| vs add_r8 | -0.161 (2/0/4), range -0.467 to +0.100 | -0.250 (2/0/4) | -0.118 |
| vs add_r4 | -0.072 (1/0/5), range -0.167 to +0.133 | -0.050 (2/0/4) | -0.035 |

Per dataset, final accuracy (seeds 41 / 42):

| Dataset | orth_r8 | add_r8 | add_r4 |
|---|---|---|---|
| Symbol-QA | 0.233 / 0.100 | 0.133 / 0.567 | 0.300 / 0.133 |
| LLM-QA | 0.267 / 0.333 | 0.433 / 0.400 | 0.400 / 0.500 |
| Real-QA | 0.633 / 0.367 | 0.567 / 0.800 | 0.500 / 0.533 |

Control means and retention ratios are derived from the paired differences in
`python -m ortho.report compare runs` (all pairs complete, so they are exact means).

## Reading the results

1. **Plain setting: no protection from the rotation.** On Symbol-QA and LLM-QA every arm ends
   at 0.200 (only the last task survives), so those datasets cannot separate the operators.
   The whole difference comes from Real-QA, where additive keeps 0.73-0.90 and orthogonal
   only 0.33-0.37. Orthogonal learns each task about as well as add_r8 (0.84 vs 0.89) but
   keeps the smallest share of it (retention ratio 0.30 vs 0.47 and 0.59). In the plain
   setting it forgets **more**, the opposite of H2.
2. **Anchored setting: lower forgetting, explained by lower learning.** Orthogonal has the
   lowest forgetting (0.146 vs 0.264 and 0.181) but also the lowest immediate accuracy (0.439
   vs 0.689 and 0.489). Its retention ratio (0.73) is about the same as add_r8 (0.70) and
   below add_r4 (0.81). It does not keep a larger share of what it learns; it learns less.
   Final accuracy is below add_r8 by 0.16 and below the parameter-matched add_r4 by 0.07
   (orthogonal lower in 5 of 6 pairs).
3. **Parameter count does not explain the gap.** Against add_r4, which trains about the same
   number of parameters, orthogonal still has lower final accuracy in both settings.
4. **Anchors help orthogonal more than additive in relative terms** (final 0.250 -> 0.322 vs
   add_r8 0.422 -> 0.483), but not enough to close the gap.

### How sure are we

Per-pair differences are large (anchored vs add_r8: -0.467 to +0.100). Paired t-tests on
final accuracy in the anchored setting give t = -1.6 vs add_r8 and t = -1.6 vs add_r4 (5
degrees of freedom, p of about 0.17-0.18). The direction is consistent across comparisons,
but no single comparison is significant with 6 pairs and 30 items per dataset. In the plain
setting the difference rests on one dataset (Real-QA, both seeds).

## Learning rates (dev tasks 50-54, seed 41)

| Arm | Setting | 5e-4 | 1e-3 | 3e-3 | 1e-2 | Chosen |
|---|---|---|---|---|---|---|
| orth_r8 | plain | 0.000 / 0.000 | 0.144 / 0.244 | **0.211 / 0.756** | 0.078 / 0.322 | 3e-3 |
| orth_r8 | anchored | 0.000 / 0.000 | 0.067 / 0.056 | **0.378 / 0.533** | 0.000 / 0.078 | 3e-3 |
| add_r8 | plain | **0.433 / 0.911** | 0.333 / 0.922 | | | 5e-4 |
| add_r8 | anchored | 0.478 / 0.611 | **0.589 / 0.756** | | | 1e-3 |
| add_r4 | plain | **0.367 / 0.767** | 0.356 / 0.944 | | | 5e-4 (tie) |
| add_r4 | anchored | 0.244 / 0.378 | **0.411 / 0.544** | | | 1e-3 |

(final / immediate, mean of 3 datasets.) At the team's 5e-4 the orthogonal operator learns
nothing: under AdamW its update `W (Q - I)` is about 12-15x smaller per step than additive's
at the same rate (`python -m ortho.lr_scale`; dev-run geometry shows weights moving about
0.1% per task at 5e-4, 1.4% at 3e-3 and 8% at 1e-2). Tuning per operator is therefore
required for a fair comparison. The additive best rates sit at the edge of a two-rate grid,
so the additive controls may be slightly underestimated; this can only widen the gap.

## Geometry (H2 mechanism)

From `orth_stats.jsonl` (one line per merged task, 196 modules), `python -m ortho.report
geometry runs`:

Report tasks, lr 3e-3, 12 runs. Mean over the 196 modules, then over the 2 seeds;
"tasks 1-4" is the mean over those tasks.

| Setting | Dataset | Rotation `\|Q-I\|_F` task 0 | Rotation tasks 1-4 | `\|dW\|/\|W\|` tasks 1-4 |
|---|---|---|---|---|
| plain | Symbol-QA | 0.57 | 0.33 | about 0.9% |
| plain | LLM-QA | 0.56 | 0.50 | about 1.4% |
| plain | Real-QA | 0.50 | 0.57 | about 1.6% |
| anchored | Symbol-QA | 0.50 | 0.12 | about 0.3% |
| anchored | LLM-QA | 0.51 | 0.14 | about 0.4% |
| anchored | Real-QA | 0.50 | 0.14 | about 0.4% |

- **The update is a true rotation.** Orthogonality error is at most 2.5e-7 in every module
  and task; row-norm drift is at most 1.3e-3, which is rounding the merged weight to bf16.
- **Task 0 is the same in both settings** (about 0.50-0.57): there is no teacher or SI
  history yet, so the anchors have nothing to hold on to.
- **From task 1 on, the anchors shrink the rotation about 3.5x** (mean 0.47 plain vs 0.13
  anchored; weights move about 1.3% vs 0.35% per task). The largest single-module rotations
  stay at 1.0-1.8 in both settings, so the anchors damp most modules rather than all of them.
- **Rotation size tracks forgetting across datasets in the plain setting.** Real-QA has the
  largest later-task rotations (0.57) and is the one dataset where orthogonal forgot much more
  than additive (final 0.35 vs 0.73-0.90); Symbol-QA has the smallest (0.33). This is a
  correlation over three datasets, not a causal test.
- **For H2:** preserving row norms (lengths) does not prevent interference here. Each task
  re-mixes input directions by a rotation of about 0.5 in the plain setting, enough to
  overwrite earlier tasks. The anchors cut that to about 0.13, and forgetting drops from 0.74 to
  0.15, but acquisition drops with it (0.84 to 0.44).

## Caveats

1. **Scale:** 6 items and 10 optimizer steps per task, 5 tasks, a 1.7B model. ComposeCL used
   a 4B model and 100 tasks; results may differ at that scale.
2. **Different learning rates per arm** (required, see above).
3. **Noise:** 30 test items per dataset and 2 seeds; differences below about 0.1 are within
   noise.
4. **Real-QA** was filtered by upstream against Qwen3-4B-Base, not re-filtered for 1.7B, so
   the base model may already know some answers; it is also the only dataset where the plain
   setting separates the operators.
5. **Evaluation is memorization** of the training questions, as in the benchmark.

## Reproduce

```bash
python -m ortho.grid --tier lr --lrs 5e-4 1e-3 3e-3 1e-2 --run
python -m ortho.grid --tier lr_controls --run
python -m ortho.grid --tier main --lr-merge 3e-3 --lr-anchored 3e-3 --run
python -m ortho.grid --tier controls --lr-merge 5e-4 --lr-anchored 1e-3 --run
python -m ortho.report compare runs
```
(on Skipjack: `ortho/skipjack/ortho_queue.sbatch` with the same arguments, see `ortho/README.md`).
