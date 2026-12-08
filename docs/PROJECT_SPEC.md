# Project specification: Beyond Additive LoRA on ComposeCL

*Course project, JHU NLP: Self-Supervised Models, Fall 2026. Last updated 2026-12-01.*

This is the single source of truth for what we are building, how the comparison is made fair,
what it costs, and what is and is not verified. Numbers marked **(estimate)** are unmeasured and
good to about 2-3x until the smoke job reports real timings. Numbers marked **(measured)** were
computed or run, and the section on verification says how.

Related files: [README](../README.md) (how to run), [RESEARCH_PLAN](RESEARCH_PLAN.md) (research
questions), `LoRA_Proposal_Fixed_main.tex` (the written proposal). A team plan page with charts
is shared with the team directly.

---

## 1. Summary

ComposeCL ([Zhang, Zhang, Khashabi, Shu, arXiv:2609.06986](https://arxiv.org/abs/2609.06986))
shows that composing complementary continual-learning mechanisms (generative replay,
self-distillation, weight regularization) with per-task merged LoRA delays forgetting over a
100-task stream. Every adapter in the paper uses the standard additive update `W + BA`.

**We hold the benchmark, task stream, anchors and recipe fixed and change only the LoRA update
operator.** Six operator families are compared with additive LoRA on retention of previously
learned associations, forgetting, acquisition of new tasks, and cost:

| Operator | One-line description |
|---|---|
| Additive (the base) | `W + rho * B A` |
| Multiplicative (hadamard) | `W + rho * (W ⊙ B A)` |
| Polynomial | `W + M + lambda * (M ⊙ M)`, `M = rho * B A` |
| Orthogonal | `W Q`, `Q` a low-rank Cayley rotation |
| Moment-gated | `W + rho * B diag(g) A`, gates from running statistics |
| Sparse rank decomposition | stored rank 8 split into groups; each token activates one group |

The owner's own piece is sparse decomposition: stored rank 8 split into groups of rank 1, 2 and 4,
compared against dense LoRA of the same *active* rank and the same *stored* rank.

**Deliverables:** (1) this repository's code and tests; (2) a results table and figures for every
operator against its matched additive control; (3) a written report (the proposal `.tex`, revised);
(4) a short list of claims we can and cannot make.

**Backbone:** Qwen3-1.7B-Base only (section 8).

**Split so far:** the sparse rank sweep, its dense controls (additive `r = 1, 2, 4`) and the additive
`r = 8` base (all four settings, with its own learning-rate sweep) belong to the
sparse-decomposition owner (Sathvik). Joy took moment-gated instead of the base setup. The README's
member list still reads "Base/Moment-Gated" for Joy; the team should update it. The other operators
are unassigned or owned as listed in the README.

**Time available:** about one week from 2026-12-01, as told to us. Confirm the real deadline.

---

## 2. Background

### 2.1 The benchmark

- **Task:** a language model learns `T` question-answer tasks one after another with no stored raw
  examples and no task identifier at inference (domain-incremental). We measure how much of each
  task it still answers after later tasks.
- **Data** (from the upstream repository, unmodified): Symbol-QA (100 tasks x 100 random key-value
  items), LLM-QA (100 tasks x 100 items, one invented topic per task), Real-QA (100 tasks x 50
  items drawn from about 10 public QA sources, filtered against Qwen3-4B-Base).
- **Evaluation measures memorization of seen queries, not generalization.** Test items are the
  training items.
- **Paper headline (as reported):** average final retention after 100 tasks rises from 1.2% for
  naive sequential fine-tuning to 34.9% for the best composition (all three anchors plus merged
  LoRA).
- **Upstream code:** https://github.com/cozheyuanzhangde/compose-cl, pinned at commit
  `6139ba35d8fe14a21a0a7ec8ebfa15e0ddd3df30` (the current `main` when checked). We never edit it.

### 2.2 Recipe we keep from the paper

10 epochs per task, batch size 8, sequence length 384, AdamW (weight decay 0.01, 5% warmup, gradient
clip 1.0), LoRA dropout 0.05 on `q, k, v, o, gate, up, down`. We use rank `r = 8`, `alpha = 2r`
(so `rho = alpha / r = 2`), not the paper's `r = 32`. Learning rate defaults to the paper's 5e-4 and
is tuned per operator (section 7.4).

### 2.3 Allocation and anchors

- **Shared LoRA:** one adapter trained across all tasks.
- **Merged LoRA:** after each task the adapter is folded into the weights and a fresh one starts.
- **Anchors** (the paper's names): `vanilla` (none), `si_sd_replay` (SI + self-distillation +
  replay, shared), `merge` (merged, no anchors), `si_sd_replay_merge` (the paper's reference
  method).

---

## 3. Questions and hypotheses

**Primary question.** With everything else fixed, does changing the update operator change how much
the model forgets?

| | Hypothesis (empirical, not assumed) | Operators |
|---|---|---|
| H1 | Elementwise nonlinear operators realize higher-rank updates at the same factor rank and retain more. | multiplicative, polynomial |
| H2 | Geometry-preserving or temporally gated updates reduce interference and forgetting. | orthogonal, moment-gated |
| H3 | A stored rank of 8 split into small groups with sparse per-token activation approaches dense rank-8 retention while activating only a fraction of the rank. | sparse |

**One primary comparison per operator, fixed in advance:** the operator against additive LoRA at
rank 8 under the same allocation (shared or merged). Every other control is explanatory and is
not used to pick a winner.

---

## 4. Scope

**In scope:** the six operators on short task streams; one backbone, Qwen3-1.7B-Base (section 8); the three
datasets; vanilla and anchored settings in both allocations where an operator supports them;
cost and memory as results.

**Out of scope:** generalization to unseen questions; behavior at 100 tasks (the paper's regime);
reproducing the paper's numbers; ranks above 8 (**capped**, see section 6.3); other backbones, the paper's Qwen3-4B included;
learned routers (a design is in section 5.4, not built); training the base model.

---

## 5. Operators

### 5.1 Definitions

`W` is the frozen weight at task entry, `B` is `m x r`, `A` is `r x n`, `M = rho * B A`.

```text
additive        dW = rho * B A
multiplicative  dW = rho * (W ⊙ B A)                      (⊙ = elementwise product)
polynomial      dW = M + lambda * (M ⊙ M),  lambda = 0.25 (fixed)
orthogonal      W' = W Q,  Q = (I - S)(I + S)^-1,  S = A^T (P - P^T) A     (B unused)
moment-gated    dW = rho * B diag(g) A,  g_k = clamp(1 / (1 + 0.5 * std_k / mean_k), 0.05, 1)
sparse          y = rho * sum over active groups k of B_k A_k x    (active set chosen per token)
```

- Moment gates use an EMA (beta 0.95) of the per-component strength `||A_k|| * ||B_k||`; `std_k` and
  `mean_k` are its running spread and mean within a task. This is a heuristic proposed for this
  project, not a published method.
- The tracker samples the strengths **once per optimizer step**, not once per forward: upstream's
  anchored loop runs two student forwards per step (task batch and replay batch), so counting
  forwards would give `merge` and `si_sd_replay_merge` different gate time constants. Eval-mode
  forwards and frozen teacher adapters never update it. Because `B` starts at zero, every
  component is still growing during a short task, so the gates sit well below 1 (about 0.3 to 0.6
  over a 10-step tiny task, by direct computation of the formula); the plain gates therefore
  partly act as a smaller learning rate, which the operator's own learning-rate sweep absorbs.
  `--moment-normalize` (an ablation, off by default) rescales the gates to average 1 so only
  relative volatility between components remains. Beta, penalty and floor are also settable;
  non-default settings get their own run directory.
- The orthogonal operator is a *low-rank Cayley* parameterization built from `A` and a small skew
  generator `P` (`P - P^T`); it is not PEFT's OFT.
- Every operator starts with a zero update (`B = 0`, orthogonal `P = 0`, gates `= 1`), so step 0
  equals the frozen model. This is tested.

### 5.2 Allocation constraints

| Operator | Shared LoRA | Merged LoRA | Why |
|---|---|---|---|
| additive | yes | yes | |
| multiplicative | yes | yes | |
| polynomial | yes | yes | |
| orthogonal | no | yes | its extra parameters are not saved in standard adapter checkpoints |
| moment-gated | no | yes | the running statistics are not saved in standard adapter checkpoints |
| sparse | yes | no | routing depends on the token, so it cannot be folded into one static matrix |

### 5.3 Ranks and parameters (Qwen3-1.7B, all seven targets, 28 layers)

Update ranks were **measured** by computing numerical rank on random matrices (96 x 128, float64;
orthogonal runs in float32 inside the operator).

| Operator | Max rank of the update at `r = 8` | Measured | Trainable params |
|---|---|---|---|
| additive | `r` | 8 | 8.7 M |
| multiplicative | `min(m, n)` (full) | 96 of 96 | 8.7 M |
| polynomial | `r(r+3)/2 = 44` | 44 (and 2, 5, 14 at `r` = 1, 2, 4) | 8.7 M |
| moment-gated | `r` | 8 | 8.7 M |
| orthogonal | `r` if `r` is even, else `r - 1` | 8; 6 at `r = 7` | 4.1 M (47% of the base) |
| sparse, groups of `g`, top-1 | `g` per token; stored rank 8 | 1, 2, 4 for `g` = 1, 2, 4 | 8.7 M |

Nominal rank is a ceiling. We also measure the **realized rank** (singular values of the trained
update) and report it.

### 5.4 Sparse rank decomposition

- Stored rank 8 is split into groups of `g` in {1, 2, 4} (8, 4 or 2 groups). With top-1, the
  active rank per token is `g`. One group (`g = 8`) is just dense rank 8 and is used as a
  correctness check, not a sweep arm.
- Routing score for a group: squared norm of its activation `A_k x`, **per token**, from that
  token's own activation only. It is therefore causal and identical in teacher-forced training,
  prefill and KV-cached decoding (an earlier sequence-mean version leaked future tokens at train
  time and mismatched at decode time; that was fixed and has a regression test).
- The hard top-k mask has no gradient and no load balancing, so a few groups can take over. Group
  selection counts are written beside every task checkpoint (`route_stats.json`) and summarized by
  `scripts/route_report.py`.
- Sparse saves no compute in our implementation (it still computes the full matmul and masks it),
  so "active compute" claims are theoretical FLOPs only.
- **Balanced router (a labelled variant, off by default).** The routing audit (section 6.5 / Dec 6)
  found the router uneven, so `--route-balance RATE` (env `ROUTE_BALANCE`, bridge `COMPOSE_ROUTE_BALANCE`)
  adds a load-balancing bias in the style of DeepSeek-V3's auxiliary-loss-free router. Each group has a
  non-trainable bias; a group is picked on its *share* of the token's activation energy plus its bias
  (so the bias has one scale for every token and module), and after every student training forward each
  group used by fewer tokens than an even share (`top_k / n_groups`) has its bias raised by `RATE`, each
  group used by more has it lowered. The gate is still the hard 0/1 mask, so the bias changes which
  groups run, not how strongly. There is no extra loss term, so upstream's training loop is untouched.
  With the rate at 0 nothing changes: no state is created, and directories, manifests and results are
  those of the plain router. The bias lives in a `lora_route` module dict so PEFT saves it with the
  adapter (the evaluation process reloads checkpoints and must route as training did) and upstream's
  `SelfDistillation` copies it into the teacher adapter by parameter name; it is removed with the
  teacher adapter, and a missing bias is an error, not a silent fallback. Only the student adapter, only
  in training mode, updates it. It assumes upstream does not use gradient checkpointing (it does not),
  because a recomputed forward would update twice. The planned rate is 0.002: in a toy simulation it
  spreads routers from mild to 30x skewed within a few hundred forwards, while 0.01 starts to make every
  token switch group together on the most skewed one. Balanced runs get a `_bal<rate>` directory suffix
  and the `sparse_bal` operator label in the tables. Result (section 7.1, Dec 6): it balances the router
  and does not raise retention.
- **Learned router (a design, not built, out of scope for this report).** The router above has no
  trained parameters: it scores each group by the squared norm of its activation, on a detached copy,
  picks the top k, and applies a 0/1 gate, so neither the choice nor any weighting is learned. A learned
  version would put a small linear map on the 8-dimensional low-rank activation `z` (not on the layer
  input), take a softmax over groups, keep the top k, renormalise over the kept groups and multiply each
  group's output by its weight. The gradient then reaches the router through those weights; the top-k
  pick itself still has none, as in a Mixtral-style router. That is `8 x n_groups` weights per module:
  64 at g = 1, about 12.5 thousand over the 196 modules, against 8.7 M adapter parameters, and they
  would be counted in the parameter budget. The load-balancing bias could stay. Routing per question
  instead of per token would pool the prompt tokens only, once, before decoding; pooling answer tokens is
  the leak the per-token design avoids, and the bridge does not yet expose where the prompt ends.
  What we expect, all hypotheses: (1) the router is a shared parameter that moves while later tasks
  train, the mechanism the unrun bias-freeze test checks for the balanced router, so it should be frozen
  after each task or left to replay under anchored training; (2) tasks already share groups (cosine 0.80
  to 0.99) and under anchored training uneven routing did not limit retention, so a gain is most likely
  under vanilla training (the base reads about 37 at mid scale) and not anchored (about 8 points of
  headroom at mid scale); (3) a minimal test is about 6 vanilla mid runs against the plain and balanced
  routers, plus dev-task rate picks.

### 5.5 Implementation notes

- Operators enter upstream through a PEFT 0.19.1 bridge (`adapter_ops/peft_bridge.py`) installed
  at interpreter start (`hooks/sitecustomize.py`); `additive` uses the unmodified upstream path.
- **Memory-lean forwards.** Polynomial and moment-gated use exact *factored* forms (polynomial's
  `M ⊙ M` is a rank-`r(r+1)/2` LoRA). Multiplicative and orthogonal *recompute* their branch in the
  backward pass. Before this, a dense weight-sized update was kept for backward for every target
  matrix: **14.7 GiB (measured)** at Qwen3-4B's real shapes and a 320-token batch; now about
  **1.2 GiB (measured)**, polynomial 1.9. At Qwen3-1.7B the old route would have kept about
  5 GiB, which would still have fit, so the fix is a safety margin there, not a requirement.
- **Moment gate log.** At every merge the bridge appends the gates baked into that task (plus the
  strength statistics and the number of tracker updates, which should equal the task's optimizer
  steps) to `checkpoints/gate_stats.jsonl`; `scripts/gate_report.py` summarizes it per task.
- **Known unfixed issue:** upstream builds its distillation/replay teacher as a second PEFT
  adapter; the orthogonal skew parameter is only created for the first adapter, so **anchored
  orthogonal runs are expected to crash at the second task**. Found by reading the code; not
  run. Plain merged orthogonal (`merge`) is unaffected.

---

## 6. Making the comparison fair

### 6.1 What "equal" can mean

Rank, trainable parameters, update rank and compute cannot all be equal at once. We choose axes
and report the rest.

| Axis | How we match it | Applies to |
|---|---|---|
| Factor rank and parameters | `r = 8` for everything (16.5 M) | additive, multiplicative, polynomial, moment-gated, sparse |
| Parameters for orthogonal | orthogonal `r = 8` has 7.7 M, so it is also compared with merged additive `r = 4` (8.3 M) | orthogonal |
| Active rank per token | additive `r = 1, 2, 4` | sparse, `g` = 1, 2, 4 |
| Realized update rank | measured, not matched | all |
| Compute | measured: GPU-hours, peak memory | all |

### 6.2 Rules

1. **Same allocation class.** Shared operators against shared additive; merged against merged.
2. **Same everything else:** one seeded subset of items, task order, anchors, epochs, batch size,
   sequence length, precision, target modules, `alpha = 2r`. Seeds change initialization and
   shuffling only.
3. **Same starting function** (zero update for every operator).
4. **Learning rate tuned for every operator, the base included**, on tasks we do not report on.
5. **Same measurement:** upstream `evaluate.py`, unmodified.
6. **Paired statistics:** all methods see identical items, so compare per item.

### 6.3 Controls, capped at rank 8

All ranks are capped at 8. The paper's `r = 32`, orthogonal `r = 16` and additive `r = 16/32`
controls are **not run**.

| Operator | Primary comparison | Extra controls (all within the cap) |
|---|---|---|
| sparse | additive `r = 8`, shared | additive `r = 1, 2, 4` (same active rank) |
| orthogonal | additive `r = 8`, merged | additive `r = 4`, merged (same parameters) |
| moment-gated | additive `r = 8`, merged | none (gates at 1 is additive) |
| multiplicative | additive `r = 8`, same allocation | none |
| polynomial | additive `r = 8`, same allocation | none |

**What the cap costs us.** With ranks capped at 8, a win for multiplicative or polynomial cannot
be separated from the extra update rank they obtain from the same parameters (full rank, or up to
44). A higher-rank additive control (`r = 32`) would separate them and costs about 1.2 A100-hours
(1.7B, shared) **(estimate)**. We mitigate by reporting realized rank and, optionally, running
polynomial and multiplicative at `r = 2, 4` against additive at the same rank, to test whether they
need a smaller factor rank.

### 6.4 Gates that must pass before any comparison

- **Zero-init:** each operator's output equals the frozen model's at step 0.
- **Parity:** sparse with one group (`g = 8`) and with all groups active reproduce additive
  `r = 8` on the same seed and data, **bit for bit** in the training-loss curve; a difference is
  a bug, not an effect. (The first parity run caught one: the bridge rounded the adapter output
  to bf16 before adding it, while PEFT keeps adapters in fp32 and rounds once, so every
  non-additive arm differed slightly from the baseline. Fixed to PEFT's order; regression test
  `test_all_groups_active_is_bit_identical_with_bf16_base_and_fp32_adapters`.)
- **Base behaves as in the paper:** anchored (`si_sd_replay`) retains more than `vanilla`.
- **Enough training:** at 6 items per task a task gets only 10 optimizer steps. A pilot must show
  the task just trained is scored high (threshold to be set from the 1.7B pilot); otherwise every
  method scores near zero and nothing can be compared.

### 6.5 Statistics

With 30 items per dataset, one metric is about +-9 points at 50% accuracy. We therefore report
paired differences per item with bootstrap intervals pooled over 3 datasets and 2 seeds, plus wins,
ties and losses; we never pick a winner from one seed or one dataset. Upstream's evaluation writes a
per-checkpoint detail log, and it does record per-item correctness (`detail_log[].results[].correct`,
confirmed Dec 4; the final checkpoint is the entry with the highest `after_task`), so the paired
analysis needs no fallback. Both seeds see the same questions per dataset, so the item-by-seed pairs
are half as many distinct questions (90 at tiny scale, 1,250 at mid): `scripts/results_table.py`
resamples questions within each dataset (both seeds of a question together), weighs the three
datasets equally like the final-retention columns, and counts wins, ties and losses over the pairs.
That interval measures test-set noise only; it does not include training-seed variation, so the
table also lists the gap between the two seeds of each arm.

---

## 7. Experimental design

### 7.1 Data and scales

| Scale | Definition | Evaluation items |
|---|---|---|
| **tiny** | first 5 tasks, 6 items per task = 30 items per dataset, 3 datasets, 2 seeds (41, 42) | 90 in total |
| **mid** | first 5 tasks, all items (100, 100, 50 per task) | 500 + 500 + 250 |

The tiny subset is built once by `scripts/make_subset.py` (seed 0) and is identical for every
method and seed. It is stratified: Symbol-QA is a seeded random 6 per task (one category);
LLM-QA gives 6 items per task from each task's single topic; Real-QA gives 6 items per task from 6
different source datasets, balanced across the 5 tasks (2 to 4 items per source overall). Train
texts, train items and test items are subset consistently. The tiny scale is a sanity scale: only
large differences are detectable. **Mid is the better experiment per hour** (about 17x the
evaluation items per task; measured Dec 4 on a dedicated A100: 3.1 min per vanilla run and 15.3 min
per anchored run, against 1 to 1.5 and 13 to 15 min at tiny scale) and is the follow-up for finalists.
The tiny scale can mislead: the sparse-over-dense gains of +8 to +20 points under anchoring that it
showed did not replicate at mid scale (Dec 5).

**Learning-rate check at mid scale (Dec 5, 24 anchored runs).** Each arm's rate was picked on the
dev tasks, and the base (5e-4) and the sparse arms (1e-3) were picked at different rates, so the
anchored deficit of sparse against the base could have been the rate. We ran the base at 1e-3 and
sparse g = 1, 2, 4 at 5e-4, so every arm has both rates (Table 1c of `results_table.py --scale mid`).
At the same rate sparse is still below the base by 12 to 16 points at 5e-4 and by 14 to 22 at
1e-3 (all intervals exclude zero), so the deficit belongs to the arm and not to the rate. The sparse
arms learn each new task as well as the base (immediate acquisition about 92%) and forget more
(37 to 48% against 27%). The base itself gains 4.1 points [2.2, 6.0] at 1e-3 over its dev-picked
5e-4, which is about twice the seed gap: the tiny-scale pick is not the best base rate at mid scale.
We keep the dev-picked rates for the main tables (re-picking from test results would tune on the
test set) and report the 1e-3 base as a sensitivity row. Anyone comparing an operator with the
anchored base should know that the base reads 71.0 at 5e-4 and 75.1 at 1e-3. Under vanilla training the
rate effect runs the other way (Dec 6, 6 runs): the base reads 36.7 at 5e-4 and 31.4 at 1e-3, -5.2
[-6.7, -3.8], so the best rate depends on the training method and 5e-4 is the vanilla base. It is
flat below that (Dec 7, 6 runs): 36.8 at 2.5e-4, +0.1 [-1.5, +1.7] against 5e-4.

**Combining groups (Dec 6, 6 anchored runs).** Sparse g = 2 with two groups active per token (active
rank 4, `sparse_g2k2`) was run at mid scale, anchored, at 1e-3, to test whether spreading the active
rank over several groups helps. It reads 64.8, between sparse g = 4 with one group (61.6) and dense
r = 4 (67.2): +3.2 [+1.2, +5.3] over g = 4 (Table 1d) and -2.5 [-4.5, -0.4] under dense r = 4 (Table
1b). It is 6.2 points below the base at the base's picked rate (Table 1) and about 10 below the 1e-3 base. Both gaps are about the size of the seed gaps (2.6 to 5.4 points), and the
interval counts test-set noise only, so they are suggestive, not conclusive. Forgetting stays at
37.2% against 26.6% for the base, and acquisition is the highest of the sparse arms (94.5%). Retention
tracks active rank for sparse and dense alike, and sparse does not beat dense at the same active
rank, so H3 (a stored rank 8 with sparse activation approaches dense rank-8 retention at a fraction
of the active rank) is not supported at active rank 1, 2 or 4. Sparse also saves no compute in our
implementation (section 5.4), so there is no efficiency gain to offset it. Not run at mid scale: g = 2 with
three groups (active rank 6) and its dense r = 6 control, or any anchored rate other than 1e-3. Vanilla
(5e-4, 6 runs, added later on Dec 6) reads 35.8: level with the base (-0.8 [-2.3, +0.6]) and with g = 4
(+0.5 [-1.1, +2.0]), and above dense r = 4 (+2.7 [+1.2, +4.3]); the advantage of two groups over one
appears under anchored training only. The tiny-scale runs follow.

**Combining groups at tiny scale (Dec 6, 12 runs: 6 vanilla, 6 anchored).** The same arm (`sparse_g2k2`,
active rank 4) at tiny scale, at the rates picked for the sparse arms (5e-4 vanilla, 1e-3 anchored).
Vanilla reads 35.0: level with the base (+0.6 [-2.8, +3.9]) and with g = 4 (+1.7 [-1.7, +5.0]), and
above dense r = 4 (+7.2 [+2.8, +11.7]). Anchored reads 40.0. Against the base at its picked rate (5e-4)
that is +7.8 [+1.1, +14.4], but the gap is the rate mismatch: the base reads 39.4 at 1e-3 (immediate
acquisition 71.1 against 57.8 at 5e-4), and the combination is +0.6 [-5.6, +7.2] against it (the
matched-rate row of `lr_check_table`; the tiny report does not print it). Against sparse g = 4
(+5.0 [+1.1, +9.4], Table 1d) and dense r = 4 (+5.0 [0.0, +10.6], Table 1b), both at 1e-3, it is ahead,
in the direction of the mid result (+3.2 over g = 4). Two groups of rank 2 beat one group of rank 4 at
both scales, and neither scale shows it beating the base. The tiny scale can mislead (above), so the
mid result carries the claim.

**Balanced router (Dec 6, 18 anchored and 18 vanilla runs at mid scale).** Sparse g = 1, 2 and 4 with the
load-balancing bias of section 5.4 at rate 0.002, 3 datasets x 2 seeds each, at the anchored rate 1e-3;
all 18 completed, and the matching plain-router runs are the comparison (Table 1e). The same three arms
were then run under vanilla training at 5e-4 (18 runs, all completed); the vanilla bullet below gives them.
- **It balances.** Normalized entropy rises from 0.64, 0.68 and 0.74 to 0.91, 0.92 and 0.93; effective
  groups from 4.5, 2.8 and 1.7 to 6.9, 3.6 and 1.9 (of 8, 4 and 2); modules with an always-on group fall
  from 15, 16 and 22% to 1, 2 and 4%, and with a dead group from 42, 20 and 6% to 11, 3 and 0%
  (`docs/route_audit.md`, section A). The bias is saved with the adapter and reloaded for evaluation, and
  peak training memory is unchanged (29.0 to 30.3 GiB against 29.1 to 30.3).
- **It does not raise retention.** Balanced minus plain: g = 1 +0.3 [-1.8, +2.4] (53.8 against 53.5),
  g = 2 -5.7 [-7.9, -3.6] (53.3 against 59.0), g = 4 -3.3 [-5.3, -1.4] (58.2 against 61.6). Against the
  base the balanced arms are 17.2, 17.7 and 12.8 points below (plain: 17.5, 12.0 and 9.4; Table 1). The
  intervals count test-set noise only, and the g = 4 loss is about the size of the seed gaps (up to 5.4
  points), so g = 1 is a tie, g = 2 is a clear loss and g = 4 a probable one.
- **Under vanilla training it is mixed.** Balanced minus plain: g = 1 +2.4 [+0.9, +4.1] (40.2 against 37.8),
  g = 2 -0.1 [-1.6, +1.5], g = 4 +0.8 [-0.7, +2.4]. The balanced g = 1 arm is +3.5 [+2.0, +5.1] over the base,
  the one vanilla sparse arm above it. At 5e-4 the gain is Real-QA only (69.2 against 64.8 plain and 57.4 base;
  Symbol-QA and LLM-QA are level) and the seed gap is 1.6 points. The vanilla base's rate is checked
  at both sides: 31.4 at 1e-3 and 36.8 at 2.5e-4 against 36.7 at 5e-4, so 5e-4 is on the base's plateau. The
  balanced g = 1 arm is flat too (39.8 at 2.5e-4, -0.4 [-2.0, +1.1] against 5e-4, with usage even at both rates: entropy
  0.96 and 0.94) and leads the base at the same rate by +3.0 [+1.3, +4.8], spread over Real-QA (+4.2) and LLM-QA (+5.1). The plain g = 1 router is the most uneven in the audit (entropy 0.69, a dead group in
  67% of modules), and balancing lifts it to 0.94 and 9%; at g = 2 and 4 the plain router is already at 0.77
  and 0.83 and balancing buys nothing. What is left is two seeds, test-set intervals only, and the anchored
  result (the same arm is 17 points below the base).
- **Even usage is not stable routing.** Under balancing, consecutive tasks use groups less alike: cosine
  0.86, 0.91 and 0.96 against 0.93, 0.95 and 0.98 for the plain router, and the most-used group is the
  same in 31, 38 and 59% of modules against 74, 76 and 85% (`docs/route_audit.md`, section B). The
  expectation that spreading load would make tasks overlap more is therefore not what happens. A
  hypothesis that fits: the bias keeps moving while later tasks train, so a token can be routed to a
  different group from the one that holds its earlier update (routing drift). It is untested; a test is
  to freeze the bias after the first task.
- **Reading.** Under anchored training uneven routing is not what limits retention for this router; under
  vanilla it may at g = 1 (one cell, two seeds; one dataset at 5e-4, two at 2.5e-4). The audit's association
  between balance and retention across arms came from active rank, the confound that audit named. The
  plain router stays the specified arm, and the balanced router is a negative result for the report.

**Routing audit (Dec 7, all 170 sparse runs, 850 task checkpoints, 42 of them balanced; `scripts/route_audit.py`, results in
`docs/route_audit.md`).** The hard top-k router has no load balancing (section 5.4), and the audit
measures what that costs, over every report-scale sparse run (tiny and mid, vanilla and anchored, g = 1,
2, 4 and g = 2 with two groups, both rates, and the balanced router). Counts include padding tokens and,
when anchored, replay.
- **Usage is uneven in every setup.** Anchored mid, g = 1: normalized entropy 0.54 at 5e-4 and 0.64 at
  1e-3 (1 = even); the router uses about 3.7 to 4.5 of the 8 stored groups; its most-used group takes
  52 to 59% of tokens against 12.5% if even; a group is dead (under 1% of tokens) in 42 to 62% of
  modules and always on (over 90%) in 15 to 19%. g = 2 and g = 4 read 0.59 to 0.74, using about 5.0 to
  5.6 of 8 and 6.4 to 6.8 of 8 stored rank, and the two-groups-active arm is the most even plain-router arm (0.91;
  7.1 of 8) and the best sparse arm (64.8).
- **Anchored training is less balanced than vanilla at the same g** (g = 1 entropy 0.54 against 0.69),
  and the loss is concentrated in `q_proj` (0.30 against 0.72), `gate_proj` (0.27 against 0.51) and
  `up_proj`, and in the last third of the layers (0.42 against 0.65 in the first third). The higher
  rate is more even than 5e-4 at the same g.
- **Tasks share groups; the router does not give each task its own.** The group-usage vectors of
  consecutive tasks have cosine similarity 0.80 to 0.99 under the plain router, the same most-used group in
  54 to 88% of modules, and 0.60 to 0.96 between the first and last task, under vanilla (0.87 to 0.96 at mid) as
  well as under replay. The usual continual-learning argument for sparse groups (different tasks update
  different groups) is not what this router does.
- **Balance and retention.** They rise together across arms, but active rank is confounded with balance
  (a larger g has fewer groups to balance). The balanced-router runs above separate the two: balancing
  did not raise retention, except at g = 1 under vanilla (+2.4). The parity runs that activate every group are left out.

**Moment-gated under anchored merging (Dec 7; 6 dev runs, 12 mid runs, 6 tiny runs).** Joy's write-up (section
12.1) left the anchored merged setting unrun because it needs about 30 GB and does not fit his
slice. We ran it on full A100s, with its own additive control. Rate: moment-gated reads 0.52 at 1e-3 and 0.24 at
5e-4 on 6 anchored-merged dev runs (`pick_lr.py --methods si_sd_replay_merge`), so it runs at 1e-3, the control's rate.
At mid scale additive r = 8 anchored merged keeps 91.8% (six runs between 88 and 95%, forgetting 1.5 to 6 points)
and moment-gated 91.1%: -0.6 [-2.1, +0.8], a tie. By dataset: Symbol-QA +2.2 [-0.1, +4.5], LLM-QA -0.7 [-2.7, +1.4],
Real-QA -3.4 [-6.4, -0.4]. Real-QA is the one interval that excludes zero and both seeds are below the base, but the
gap is smaller than the additive base's own Real-QA seed gap (4.8 points). Under plain merging the Real-QA gap was
-12.4 (Joy, slice), so replay and self-distillation absorb most of it. The gate logs reproduce his numbers (mean gate
0.89 on Real-QA with 70 tracker updates per task, 0.96 on the other two with 130, spread about 0.003, none at the
floor): moment-gated is additive scaled by one number per task, anchored or not, and H2's mechanism does not occur.
A reading that fits, and is a hypothesis: when the anchors already protect earlier tasks there is little for a
uniform down-scaling to change. The base keeps 91.8 here, so the mid scale leaves about 8 points of headroom and
could not show a large gain even if there were one. At tiny scale the six runs read 44.4 against the control's 52.2, -7.8 [-14.4, -1.1]: it learns less (immediate acquisition 62.2 against 72.8, with gates near 0.58 at 10 steps per task, as Joy found under plain merging) and forgets the same (27.1 for both), so the tiny scale cannot judge it.

**Multiplicative / Hadamard (Dec 3 to 7, Ryan Binder, grid 2 A100s; `runs/hadamard/`, decision log in
`docs/HADAMARD_PIPELINE.md`).** `dW = 2 (W ⊙ BA)` learns nothing at the team's rates (immediate acquisition
0.00 at 5e-4 and 0.00 to 0.03 at 1e-3 on the dev tasks), because each update entry is scaled by `|W|`
(mean 0.027). Its dev sweep was extended upward under an opt-in acquisition gate (`pick_lr.py --min-acq
0.10`) and picked vanilla 5e-3, anchored 1e-2, and 2e-2 for both merged settings (4e-2 collapses). Grid 2's
additive r = 8 cells are bit-identical to the grid 1 / A100-partition ones, so the runs share the team's tables. Results
(docs/RESULTS.md, point 8): at mid scale, vanilla +16.7 [+14.7, +18.7] over the base, the only arm ahead of it
at mid scale by more than a few points; anchored -12.7 at the dev pick 1e-2, but +2.8 / -1.4 against the
base at 5e-4 / 1e-3 when run at 5e-3 (a sensitivity check; the pick stands). Tiny merged: anchored +19.4
[+11.1, +27.8]. Realized rank is about 1,430 by 99% energy against 7.5 for additive r = 8, so the
structure and the rank are confounded at r = 8; `--tier had_ranks` is the test that would separate them.

**The stratified dataset to work with.** Two fixed subsets per dataset are kept in the repo under
`data_subsets/` (about 120 KB in total; see its README). Everyone uses these exact items.

| Dataset | Report subset: upstream tasks 0 to 4 | Dev subset for learning-rate tuning: tasks 50 to 54 | Stratified by |
|---|---|---|---|
| Symbol-QA | `symbol_qa_T5_n6_s0`: 5 tasks x 6 items | `symbol_qa_T5_n6_s0_o50` | task (one category, so a seeded random 6 per task) |
| LLM-QA | `llm_qa_T5_n6_s0`: topics corals, canals, lighthouses, archipelago leagues, minerals | `llm_qa_T5_n6_s0_o50`: architects, clocks, cuisines, balloon flights, founding charters | each task's single topic |
| Real-QA | `real_qa_T5_n6_s0`: 6 sources per task, 2 to 4 items per source overall | `real_qa_T5_n6_s0_o50`: exactly 3 items from each of the 10 sources | source dataset, balanced across the stream |

The report subset is for results (30 items per dataset, 90 in all). The dev subset exists only to
choose learning rates and is never reported on. Both are seeded (subset seed 0) and identical for
every method and training seed, which is what makes the comparisons paired. Rebuild with
`scripts/make_subset.py`; run directories carry `_T5_n6` and, for dev tasks, `_o50`, so results
from different subsets can never combine by accident.

### 7.2 Settings

| Setting | Anchors | Allocation | Run by |
|---|---|---|---|
| `vanilla` | none | shared | additive, sparse, multiplicative, polynomial |
| `si_sd_replay` | SI + self-distillation + replay | shared | additive, sparse, multiplicative, polynomial |
| `merge` | none | merged | additive, multiplicative, polynomial, orthogonal, moment-gated |
| `si_sd_replay_merge` | SI + self-distillation + replay | merged | the same five (the paper's reference) |

Multiplicative and polynomial may run shared-only to save budget (their merged settings are about
half of their cost).

### 7.3 Arms

| Arm group | Arms | Planner tier |
|---|---|---|
| Sparse rank sweep + dense controls | additive `r = 1, 2, 4, 8`; sparse `g = 1, 2, 4` (top-1); shared settings | `ranks` (84 runs at tiny, 3 datasets, 2 seeds) |
| Merged base and orthogonal's control | additive `r = 4, 8`; merged settings | `merged` (24 runs) |
| Parity checks | additive `r = 8`, sparse `g = 8`, sparse all-groups; `vanilla`, seed 41 | `parity` (3 runs) |
| Smoke | one anchored sparse run, 2 tasks | `smoke` (1 run) |
| Pilot | additive `r = 8`, `vanilla`, Symbol-QA | `pilot` (1 run) |
| Learning-rate sweep (dev tasks 50 to 54) | additive `r = 8` (the base), additive `r = 2` (stands in for the controls), sparse `g = 2` (stands in for the sparse family); 5e-4 and 1e-3; 1 seed | `lr` (36 runs; split with `--arms`) |
| The base | additive `r = 8` in all four settings | `base` (24 runs; merged runs prune their checkpoints) |
| Learning-rate sweep, merged-only operators (dev tasks 50 to 54) | additive `r = 8` and moment-gated `r = 8`; both merged settings; 5e-4 and 1e-3; 1 seed | `lr_merged` (24 runs) |
| Moment-gated | moment-gated `r = 8`, both merged settings; compared with additive `r = 8` merged from `base` | `moment` (12 runs) |
| Other operators | multiplicative, polynomial, orthogonal `r = 8` | **not yet in the planner** |

### 7.4 Learning rate and the pilot

Operators scale updates differently (multiplicative multiplies by the small entries of `W`), so
each operator, **including the base**, gets the same grid: 5e-4 and 1e-3, plus 2e-3 only if the best
sits at the edge. Tuning uses one seed on tasks we do not report on (for example tasks 50 to 54).
Dev tasks 50 to 54 come from `--task-offset 50` on the subset builder (built and tested), and
`scripts/pick_lr.py` reads the sweep and names a rate per arm family, keeping 5e-4 when scores are
within 0.02 of the best. Learning rates are tuned
separately on every backbone and never carried over.

**How the sparse and dense-control grid was queued (grid 1).** The A100 queue was too long to run the
sweep and then the grid one after the other, so the `ranks` tier (7 arms, 2 methods, 2 seeds,
3 datasets) was submitted at **both** 5e-4 and 1e-3 while the sweep was still queued. The learning
rate for each arm family is still chosen **only** from the dev-task runs by `pick_lr.py`; the
report-task runs at the other rate are cancelled if still queued, or ignored, and are never used
to choose or to report. Only the chosen rate's results enter the tables.

**Amendment: the rate is chosen per arm family and per training method.** The first pick pooled
`vanilla` and anchored (`si_sd_replay`) runs and chose 1e-3 for the dense controls and 5e-4 for the
sparse family (a tie within 0.02, so the paper's rate won). The first report-task runs then showed
anchored runs barely learning each task at 5e-4 (Symbol-QA immediate acquisition 0.00 for add
`r = 1` and `r = 2`; 0.03 to 0.47 for add `r = 4`, `r = 8` and the sparse arms), and the dev
runs show why pooling misled: anchoring starves at the 10 optimizer steps a 6-item task gets, so
it prefers 1e-3 (dev acquisition for sparse `g = 2` rises 0.37 to 0.50, 0.73 to 0.80 and 0.53 to
0.70 on Symbol-, LLM- and Real-QA), while vanilla sparse prefers 5e-4 (Real-QA final retention
falls from 0.47 to 0.20 at 1e-3). The same rule (best mean final retention on the dev tasks, ties
within 0.02 keep 5e-4), applied separately per method, gives: dense controls 1e-3 for both
methods; sparse `vanilla` 5e-4; sparse `si_sd_replay` 1e-3. `pick_lr.py` prints this table.
Disclosure: what prompted the amendment was seeing low acquisition in the first finished
report-task runs; the rates themselves come only from the dev-task runs above (no new dev runs
were made). The 18 anchored sparse report runs at 1e-3 were re-queued after the amendment.

**The additive `r = 8` base** has its own dev-task sweep (`--tier lr --arms add_r8`, 12 runs), and
its rate is chosen per method by the same rule. The dev sweep covers `vanilla` and `si_sd_replay`
only; the merged settings (`merge`, `si_sd_replay_merge`) reuse the rate chosen for the matching
shared method (`vanilla` and `si_sd_replay`). That is an assumption, not a measurement. The base's
shared settings are queued at both rates inside the `ranks` grid and its merged settings at both
rates in their own batch, so whichever rate wins is already on the queue. The merged-LoRA path has
not been run on this stack yet; the first merged job to start is the smoke test of it.

### 7.5 Run layout

`runs/<dataset>/<method>/<operator>/r<rank>_<placement>[_<model>]_T<tasks>[_n<items>][_g<group>k<topk>][_lr<lr>]/seed_<seed>/`
The suffix keeps different horizons, item counts, backbones, sparse settings and learning rates
apart (an earlier layout let a 2-task smoke run share a directory with a 5-task run).

---

## 8. Backbone

**Decision (2026-12-01): Qwen3-1.7B-Base is the only backbone.** No Qwen3-4B or Qwen3-0.6B runs are
planned; pilots, the smoke job and the grid all run on 1.7B.

Why: it costs about half of the paper's model, and its worst-case memory fits a 20 GB slice (the
paper's model does not). Operator comparisons are made against additive LoRA *on the same model*, so
they do not need the paper's backbone.

| Model | bf16 weights | LoRA `r=8` params | Rough peak at 8x40 / 8x150 / 8x384 tokens | One anchored 5-task run on a slice | Tiny plan, all operators |
|---|---|---|---|---|---|
| **Qwen3-1.7B-Base (used)** | 3.2 GiB | 8.7 M | 4.9 / 8.0 / 14.8 GiB | 27 min | 22.1 A100-h |
| Qwen3-4B-Base (the paper's; not used) | 7.5 GiB | 16.5 M | 9.7 / 14.4 / **24.4** GiB | 51 min | 42.0 A100-h |
| Qwen3-0.6B-Base (not used) | 1.1 GiB | 5.0 M | 2.5 / 4.8 / 9.8 GiB | 18 min | 13.8 A100-h |

Dimensions come from each model's `config.json`, and a build of each model on PyTorch's meta device
confirmed the parameter counts and all seven LoRA target shapes (**measured**). Peak memory and
hours are **(estimate)**: the speed ratio is a guess (half by layer count, half by non-embedding
parameters), and the vocabulary logits do not shrink with the model.

**The plan on Qwen3-1.7B (estimates):**

| Item | Value |
|---|---|
| Tiny plan, all operators | 22.1 A100-h (33 with a 50% buffer) |
| On class-cluster slices | about 77 slice-hours, about 39 hours of wall-clock on our two slices |
| Longest single tiny run | about 1.2 h on a slice (cap 4 h) |
| Smoke job / pilot | about 17 min / 14 min on a slice |
| Jobs the planner covers so far (tiny, 3 datasets, 2 seeds) | `ranks` 84 (8.4 A100-h), `merged` 24 (2.7), `parity` 9 (0.6) |

**Grid 1 full-A100 hours are not needed for the grid.** The 60-hour pool is free for a mid-scale
confirmation on 1.7B (all items per task): Symbol-QA with 3 seeds is about 18 A100-h (30% of the
pool), and all three datasets with 2 seeds about 33. The 84-run mid grid (all seven arms, three datasets, two seeds) ran Dec 4 to 5 on the A100
partition instead, with two runs per GPU, and used about 11.7 allocated A100-h; the grid 1 pool was not
touched.

**What we give up.** Nothing in the paper's numbers can be compared directly, and there is no
cross-scale check: every claim holds for this backbone only. The Real-QA stream was filtered against
Qwen3-4B-Base and is not re-filtered for 1.7B (the runner prints a note), and upstream's per-dataset
replay settings were tuned on 4B; both affect every operator equally. The other backbones stay
supported by the tools (`--model qwen3-4b`, `--model qwen3-0.6b`) if the decision changes.

---

## 9. Compute and hardware

### 9.1 Platforms

| | Grid 1 | Class cluster |
|---|---|---|
| Login | ssh key | browser MFA |
| Scheduler | Slurm | Slurm |
| Partition / GPU | `gpu-a100`, account `a100acct` (GPU model and VRAM not shown by Slurm) | `interactive_gpu`, `--gres=gpu:2g.20gb:1` (A100 MIG slice, about 20 GB) |
| Limits | 30 jobs at once; every A100 was allocated when last checked | jobs capped at 4 h (default 2 h); one of two nodes was down (about 24 of 48 slices for the class, if the nodes are equal) |
| Our allocation | 3 people x 4 h + 2 people x 24 h = about 60 full-A100 hours | 2 slices at once |
| Billing | not known | billed per CPU, per GB and per slice; request only 3 CPUs and 6 GB (`MaxMemPerCPU` = 2000 MB) |
| Internet | login node yes | login node reaches HuggingFace; compute nodes **unknown** |
| Disk | home near its quota (about 905 of 1000 GB used) | home shows 88 GB free |

A class-cluster slice is assumed about **3.5x slower** than a full A100 **(estimate)**: by the MIG name
it has 2 of 7 compute units, which the course page does not state. Prefetch models on a login node;
fail fast in the job if the model is not cached.

### 9.1.1 What the first week measured (Dec 3 to 4)

- **Grid 1 `e04` and `e05` have no working CUDA** (no `nvidia-fabricmanager`, `cudaGetDeviceCount`
  Error 802). PyTorch silently falls back to CPU, so a job there "succeeds" about 15x slower with
  different numbers. Both nodes are excluded (`--exclude=e04,e05`), and both run scripts refuse to
  train without CUDA (exit 75). 22 vanilla results that had trained on CPU were set aside and queued again.
  This needs a report to the grid 1 admins; it is not ours to fix.
- **A class-cluster MIG slice cannot run anchored (`si_sd_replay`) runs.** Anchored runs peak at about
  **30 GB** of GPU memory (measured on a full A100: 30,036 MB allocated); vanilla runs peak at
  about 6 GB. A slice has about 19.5 GiB, and the partition is `OverSubscribe=YES:4`, so another
  user's process can share it (one held 6 GB). Anchored runs on a slice ran out of GPU memory
  alone and shared (60 of the 120 first runs). Slices are used only for cheap vanilla and
  merged runs, as a cross-check, and **never mixed into a table**: a slice and a full A100
  differ in the 4th digit of the first-step loss, which grows over about 10 steps per task, and the
  final accuracies differed (immediate 63% vs 80% on one cell).
- **The A100 partition gives full A100-SXM4-80GB GPUs** (the lab's
  allocation; all 13 nodes were busy, yet the three 4 h jobs we queued started
  within 10 minutes). One vanilla cell re-run there is **bit-identical** to grid 1
  A100 run (accuracy matrix, summary metrics and every generated answer).
- **Anchored runs are not bit-reproducible, even on one cluster.** The same anchored cell
  (Symbol-QA, sparse `g = 1`, seed 41) run twice on the A100 partition gave identical accuracy matrices and
  summary metrics but 4 of 150 generated answers differed; the A100 partition against grid 1 also differed in 4 of 150.
  The cross-cluster difference is therefore the size of ordinary run-to-run noise, and
  `scripts/parity_check.py --tolerate-answers 0.03` is the acceptance test for a new GPU type.
  **Rule:** grid 1 A100 and A100-partition results may share a table; MIG-slice results may not.
- **Disk.** The class cluster's home quota is 94 GB, and it filled with merged-LoRA models (3.3 GB each even
  after pruning) and the debris of failed runs, which killed a worker. Class-cluster runs now write to
  the project storage area (`runs` is a symlink), and `--drop-merged-models` deletes a merged
  run's models once it is scored.
- **Workers.** One queued GPU job that runs many experiment runs (`slurm/worker.sbatch`,
  `worker_skipjack.sbatch`, `worker_arch_a100.sbatch`; work list from `scripts/make_worklist.py`)
  waits in the queue once instead of once per run. A run whose log is silent for 30 minutes is
  killed and released for retry; two stalls in a row end the worker (a class-cluster worker once
  sat 4 h on the first step of a run).

### 9.2 Estimated hours per operator (tiny, 3 datasets, 2 seeds, full-A100 hours)

| Operator | 4B | 1.7B | 0.6B |
|---|---|---|---|
| additive `r = 8` (base, 4 settings) | 4.9 | 2.5 | 1.5 |
| additive `r = 1, 2, 4` (controls, shared) | 6.8 | 3.5 | 2.2 |
| sparse `g = 1, 2, 4` (shared) | 6.9 | 3.6 | 2.2 |
| multiplicative (4 settings) | 9.7 | 5.3 | 3.6 |
| polynomial (4 settings) | 5.0 | 2.6 | 1.5 |
| orthogonal `r = 8` (merged) | 3.3 | 1.7 | 1.1 |
| moment-gated (merged) | 2.7 | 1.4 | 0.8 |
| additive `r = 4`, merged (orthogonal's control) | 2.7 | 1.4 | 0.8 |
| **Total** | **42.0** | **22.1** | **13.8** |

The plan uses the 1.7B column. Class-cluster hours are these x 3.5 (1.7B: 77 slice-hours; 4B: 147,
not planned). Assumptions in
`scripts/make_grid.py`: about 0.3 s per training step; anchored tasks cost about 2.4x per step
plus about 90 s of replay generation that does not shrink with the data; evaluation scores every
checkpoint on the whole stream (about 20 s reload plus 18 s per 256 prompts); merged methods add
about 25 s per task. Multiplicative is the one operator still modeled as slow (2.5x training, 4x
generation, because it builds a dense update on every forward and decoding step).

### 9.3 Memory on a 20 GB slice

Weights plus activations plus the vocabulary logits, which do not shrink with the model
**(estimate)**: Qwen3-1.7B fits a Symbol-QA-sized batch, a typical Real-QA batch and the worst case
(8 sequences of 384 tokens, about 15 GiB); Qwen3-4B would not fit the worst case (about 24 GiB),
which is one reason it is not used. After the memory
fixes every operator has about the same footprint, so the fit depends on model and batch, not
operator. Upstream already logs peak memory (`mem_log.jsonl`); `scripts/peak_memory.py` summarizes
it and flags runs over 20 GB. **No run has measured this yet.**

### 9.4 Commands

All from the repo root, in the `composecl` environment.

```bash
python -m pytest tests -q                         # not bare pytest: it also collects third_party
python scripts/model_table.py                      # compare the three backbones
python scripts/cost_table.py --scale tiny --seeds 2 --model qwen3-1.7b
python scripts/make_subset.py --dataset real_qa --n-tasks 5 --items-per-task 6
python scripts/make_grid.py --tier smoke --platform skipjack --model qwen3-1.7b         # print only
python scripts/make_grid.py --tier ranks --scale tiny --datasets all --platform skipjack --model qwen3-1.7b
python scripts/make_grid.py --tier merged --scale tiny --datasets all --platform skipjack --model qwen3-1.7b
# learning-rate sweep, split by arm (use whichever platform is available):
python scripts/make_grid.py --tier lr --arms add_r2 sparse_g2 --scale tiny --datasets all --platform clsp --model qwen3-1.7b
python scripts/make_grid.py --tier lr --arms add_r8 --scale tiny --datasets all --platform clsp --model qwen3-1.7b
python scripts/make_grid.py --tier base --scale tiny --datasets all --platform clsp --model qwen3-1.7b
python scripts/pick_lr.py runs                      # which rate won on the dev tasks
# add --submit to queue; --budget N warns if the grid will not fit N A100-hours
python scripts/peak_memory.py runs --limit-mb 20000 --newest 2
python scripts/route_report.py <run_dir>           # sparse group usage per task
# moment-gated: merged learning-rate sweep, then the main runs at the chosen rate
python scripts/make_grid.py --tier lr_merged --scale tiny --datasets all --platform clsp --model qwen3-1.7b
python scripts/pick_lr.py runs --methods merge si_sd_replay_merge
python scripts/make_grid.py --tier moment --scale tiny --datasets all --platform skipjack --model qwen3-1.7b --lrs <rate>
python scripts/gate_report.py <run_dir>            # moment gates per task
```

---

## 10. Repository map

| Path | Purpose |
|---|---|
| `adapter_ops/operators.py` | operator math, factored forwards, per-token sparse router, moment tracker |
| `adapter_ops/peft_bridge.py` | PEFT 0.19.1 integration; routing statistics; recompute for dense branches |
| `hooks/sitecustomize.py` | installs the bridge in upstream train and eval processes |
| `scripts/run_experiment.py` | wraps upstream `train.py` / `evaluate.py`; run-directory naming; model, subset, learning-rate options |
| `scripts/make_grid.py` | plans and submits jobs; estimates; platforms (`clsp`, `skipjack`); tiers |
| `scripts/make_subset.py` | stratified, seeded subsets of the task stream |
| `scripts/cost_table.py`, `model_dims.py`, `model_table.py` | cost model, model architectures, backbone comparison |
| `scripts/peak_memory.py`, `route_report.py`, `route_audit.py`, `gate_report.py`, `pick_lr.py`, `aggregate.py` | peak memory, sparse routing usage, moment-gate behaviour, learning-rate choice, results table |
| `scripts/results_table.py` | the main comparison tables: each arm against additive `r = 8`, paired per item, with rows kept for the other operators (reads the same result trees; `aggregate.py` stays the flat per-run CSV) |
| `slurm/run_operator.sbatch`, `slurm/run_skipjack.sbatch` | job templates |
| `configs/experiments.yaml`, `docs/` | shared grid, research plan, this spec |
| `tests/` | 98 CPU tests: operators, bridge (output, gradients, memory), planner, subsets, cost model |
| `third_party/compose-cl/` | upstream clone, pinned; **not vendored, not committed** |

The local project folder is **not a git repository**; the GitHub repository
(`Manikrishneshwar/Non-additive-LoRA-analysis-`) has a separate `multiplicative` branch. These
changes still need a branch and pull request.

---

## 11. Work plan

Five phases; **no phase starts until the gate before it passes.**

| Phase | Work | Gate |
|---|---|---|
| 0 Hardware and smoke | one anchored sparse job on Qwen3-1.7B on a 20 GB slice | GPU visible, driver works, peak memory under 20 GB, real per-task times read |
| 1 Pilot and fixes | tiny additive pilot on 1.7B; zero-init and parity tests on GPU; orthogonal teacher fix | trained task scores high; parity passes |
| 2 Learning rates | 2 values per operator and the base, on separate tasks | one learning rate chosen per operator |
| 3 Main grid | 3 datasets, 2 seeds, tiny scale (mid scale for finalists, on grid 1 if wanted) | every run has `results.json`; hours kept back for reruns |
| 4 Analysis and report | paired tests, realized rank, routing logs, proposal revision | claims limited to what 30 items per dataset can support |

| Work package | Owner | Status |
|---|---|---|
| Class-cluster access, environment, model prefetch | [owner] | not started; needs the user's MFA login |
| Smoke job on a slice with peak memory | [owner] | Grid 1 A100: pilot, anchored smoke and GPU parity **done** (peak about 4 GB for tiny runs; the old 4B smoke 1942588 timed out and is not needed); class cluster not run |
| Base setup: additive `r = 8` in all four settings, plus its learning-rate sweep (`--tier base`, `--tier lr --arms add_r8`) | sparse owner (was Joy) | queued on grid 1: shared settings inside the `ranks` grid; merged settings 1946496 to 1946519 (both rates); dev-task LR sweep 1946484 to 1946495. Merged runs have not executed yet |
| Learning-rate sweep for the sparse arm and dense controls (`--tier lr --arms add_r2 sparse_g2`) | sparse owner | **done** (1942873 to 1942896); picked per method, see section 7.4 |
| Orthogonal teacher-adapter fix | [owner] | not started (blocks anchored orthogonal) |
| Memory-lean multiplicative, polynomial, moment, orthogonal | [owner] | **done**; verify peak memory on a slice |
| Task-offset option for dev tasks, `lr` tier, learning-rate picker | sparse owner | **done**, tested |
| Realized-rank script (singular values of the trained update) | [owner] | not built |
| Planner arms for moment-gated (`lr_merged`, `moment` tiers), once-per-step gate updates, gate log | Joy | **run** in the `merge` setting at tiny and mid scale on a slice (section 12.1); update count seen on GPU; anchored merged **run** on full A100s (Dec 7, section 7.1): ties the additive base at mid scale |
| Planner arms for multiplicative, polynomial, orthogonal | [owner] | not built |
| Confirm per-item correctness in upstream's evaluation log | [owner] | not checked |
| Branch and pull request for shared files | [owner] | not started |

**Definition of done:** every operator has its primary comparison with an interval; the sanity
gates passed and are reported; all hours and peak memory are reported as measured; the report
states what the tiny scale can and cannot support; the code and tests are in the team repository.

---

## 12. Evaluation and reporting

- **Primary metric:** final retention, the mean accuracy on all tasks after the last task.
- **Secondary:** forgetting, accuracy on each task just learned, GPU-hours, peak memory, trainable
  parameters, realized update rank, and for sparse the entropy of group selection.
- **Figures:** accuracy matrices per arm; retention differences with intervals; singular-value
  spectra of the trained update; sparse group usage across tasks; retention next to cost.
- **Claims we will not make:** generalization, behavior at 100 tasks, differences smaller than the
  intervals, and (with ranks capped at 8) any attribution of a multiplicative or polynomial win to
  structure rather than extra update rank.

### 12.1 Moment-gated under merging: what it showed (Dec 5, class cluster)

Moment-gated `r = 8` against additive `r = 8`, both in the `merge` setting at 5e-4 (the rate each
picked on dev tasks 50 to 54), Qwen3-1.7B-Base, seeds 41 and 42. Every run here trained on a
a class-cluster **3g.40gb MIG slice**, so by the rule in section 9.1.1 these numbers form their own table
and are **not** mixed with the A100-partition or grid 1 A100 tables; the two operators ran on the same slice
type, so the comparison between them stands. Values are percentages, means over the two seeds.

**Mid scale** (all items per task; 11 of 12 runs, about 2.1 slice-hours):

| Dataset | Operator | Final retention | Immediate | Forgetting | Forward | Seed gap (final) |
|---|---|---|---|---|---|---|
| LLM-QA | additive | 31.3 | 96.4 | 81.4 | 1.2 | 4.2 |
| LLM-QA | moment | 28.8 | 95.7 | 83.6 | 0.8 | 2.0 |
| Real-QA | additive | 59.4 | 99.8 | 50.5 | 1.5 | 5.2 |
| Real-QA | moment | **47.0** | 99.4 | **65.5** | 2.0 | 1.2 |
| Symbol-QA | additive | 20.8 | 79.8 | 73.7 | 0.0 | 0.8 |
| Symbol-QA | moment (seed 41 only) | 21.2 | 77.8 | 70.8 | 0.0 | n/a |

**Tiny scale** (6 items per task, 12 runs): final retention additive to moment 20.0 to 18.3
(LLM-QA), 86.7 to 65.0 (Real-QA), 20.0 to 0.0 (Symbol-QA); immediate acquisition 96.7 to 60.0,
100 to 98.3, 70.0 to 3.3.

**Gates** (`scripts/gate_report.py`, seed 41, mid scale):

| Dataset | Tracker updates per task | Mean gate | Min to max | Spread across a module's components | At the 0.05 floor |
|---|---|---|---|---|---|
| Real-QA | 70 | 0.89 | 0.86 to 0.90 | 0.002 to 0.003 | 0% |
| LLM-QA | 130 | 0.96 | 0.92 to 0.97 | 0.003 to 0.004 | 0% |

What this supports:

- **Tiny scale cannot judge moment-gated.** At about 10 optimizer steps per task the gates sit near
  0.57 and moment barely learns (Symbol-QA immediate 3.3 against 70.0); its lower tiny-scale
  forgetting is the absence of learning, not retention. At mid scale it learns as well as additive
  on every dataset.
- **Moment-gated never forgets less than additive.** It ties on LLM-QA and Symbol-QA (gaps within
  the seed gap) and forgets more on Real-QA: 15 points more forgetting and 12.4 points lower final
  retention, with both moment seeds below both additive seeds and the same direction at tiny scale
  (Real-QA forgetting 16.7 against 41.7). The gap exceeds the seed gap and a rough test-set noise of
  about 3 points at 250 questions per seed (a binomial estimate; `results_table.py`'s paired
  interval covers merged runs only at tiny scale and was not run on these).
- **The gate does not select components.** Within a module the gates differ by about 0.003, so in
  practice moment-gated is additive scaled by one number per task (0.89 on Real-QA, 0.96 on
  LLM-QA). H2's mechanism, favouring stable components over noisy ones, does not occur at this
  horizon, so H2 is **not supported** for moment-gated under merging.
- **How far moment departs from additive follows how far the gates sit below 1**, which follows the
  steps per task: 0.57 (tiny, underfits), 0.89 (Real-QA, forgets more), 0.96 (LLM-QA, ties). Why a
  lower uniform gate costs retention on Real-QA is a hypothesis, not a measurement; the test is the
  `--moment-normalize` ablation (gates rescaled to average 1).
- **The gate tracker updates on GPU as designed:** 70 and 130 updates per task, fewer on the
  shorter Real-QA stream (still to be matched against the optimizer step count in the training log).

Anchored merged (`si_sd_replay_merge`) needs about 30 GB and does not fit a slice, so it was run
separately on full A100s (24 runs, Dec 7); the result is in section 7.1 (a tie with the additive base
at mid scale). Not run yet: Symbol-QA moment seed 42 at mid scale on the slice; the
`--moment-normalize` ablation. Mid runs reuse the rates picked at tiny scale, as the rest of the mid grid does.

---

## 13. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| GPU path untested; torch is a CUDA 13 build | no GPU on an older A100 driver | the job prints the driver; reinstall torch from a cu12x index if needed |
| Anchored orthogonal crash (teacher adapter) | no anchored orthogonal runs | add the skew parameter to every adapter the bridge sees |
| Multiplicative still builds a dense update each forward and decode step | slower; the slowest operator in the plan | run shared-only if hours are short; check peak memory |
| 30-item evaluation noise (about +-9 points per dataset) | small effects invisible | paired analysis; mid scale for finalists |
| 10 optimizer steps per task | every method near zero | pilot gate before the grid |
| Sparse routing collapse | groups unused | log selection counts; report entropy |
| Queue and capacity (one class-cluster node down; grid 1 A100s busy) | jobs wait; budget unusable | small jobs with time caps; submit early; grid 1 for reruns and a mid-scale confirmation |
| Billing on the class cluster | unknown limit | request 3 CPUs and 6 GB; release slices promptly |
| Disk (8 GB merged checkpoint per task) | quota | prune after evaluation; ask for scratch space |
| One backbone only | results may not carry to other scales or to the paper's numbers | state every claim for this backbone; a mid-scale confirmation tests item-count noise, not scale |

---

## 14. Open questions

1. How will the 60 grid 1 A100-hours be used now that no 4B runs are planned (section 8)?
2. Does the class cluster's `interactive_gpu` QoS limit slices per user, and why did a trivial test job
   queue while a node showed idle?
3. Do class-cluster compute nodes have internet, and what is the driver version?
4. Is there a billing limit for the class?
5. Does upstream's evaluation log record per-item correctness?
6. What is the real deadline?
7. Who owns each work package?

---

## 15. What is verified and what is not

**Measured or run:**
- 98 CPU tests pass on the grid 1 login node (operators, bridge, planner, subsets, cost model).
- Numerical rank of each operator's update (section 5.3), including the polynomial bound `r(r+3)/2`
  and orthogonal's even-rank rule.
- Autograd-stored bytes for the old and new forwards at Qwen3-4B's real matrix shapes.
- Upstream repository and pinned commit exist; the task-data layout; model configs for all three
  backbones; parameter counts reproduce the published sizes (4.02 B, 1.72 B, 0.60 B), and a
  meta-device build of each model matched all seven LoRA target shapes and the `r = 8` totals.
- The tiny subsets build on the real upstream data for all three datasets.
- Class-cluster facts from the course page and from the team's own `sinfo` / `scontrol` / `df` output.

**Not verified:**
- Any GPU run; CUDA 13 wheels on A100 nodes; the class-cluster environment.
- Peak memory on a 20 GB slice; real timings; the 3.5x slice slowdown; the 0.58 and 0.45 speed ratios.
- Every hour figure in this document.
- Per-item correctness in upstream logs; the anchored-orthogonal crash (found by reading, not run).

---

## 16. References

- Zhang, Zhang, Khashabi, Shu. *Continual Learning Mechanisms Compose for Long-Horizon
  Memorization.* arXiv:2609.06986, 2026. Upstream code: github.com/cozheyuanzhangde/compose-cl.
- Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022.
- Lialin et al. *ReLoRA: High-Rank Training Through Low-Rank Updates.* ICLR 2024 (merge and restart).
- Schulman et al. *LoRA Without Regret.* Thinking Machines Lab, 2025.
- *HiRA: Parameter-Efficient High Rank Adaptation.* ICLR 2025 (Hadamard high-rank updates).
- Qiu et al. *Controlling Text-to-Image Diffusion by Orthogonal Finetuning.* NeurIPS 2023.
- *SMoRA: Each Rank Could Be an Expert.* arXiv:2501.15103, 2025.
- "Using a GPU on the class cluster", course reading, 2026-10-20.
