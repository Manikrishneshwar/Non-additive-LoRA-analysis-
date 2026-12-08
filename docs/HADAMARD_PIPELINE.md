# Hadamard (multiplicative) operator: pipeline on grid 2

*Owner: Ryan Binder. Companion to [PROJECT_SPEC](PROJECT_SPEC.md); the spec stays the source of
truth for the protocol. This page says what the hadamard piece is and how to run it here.*

## 1. What this piece is

The operator is `dW = rho * (W ⊙ BA)` with `rho = alpha / r = 2`, the same `A`, `B` factors and
trainable parameters (8.7 M at `r = 8` on Qwen3-1.7B) as additive LoRA. Because every entry
of `BA` is multiplied by the matching entry of the frozen weight, the update is **full rank** (spec
5.3), while additive's is rank `r`. That gives hypothesis **H1**: elementwise nonlinear operators
realize higher-rank updates at the same factor rank and retain more.

**Primary comparison (fixed in advance, spec 3 and 6.3):** `had_r8` against additive `r = 8`
(`add_r8`, the base) **under the same allocation and anchors**, on the tiny report subsets (3
datasets x 30 items, seeds 41 and 42). Hadamard supports both allocations, so there are four cells:

| Setting | Anchors | Allocation | Hadamard run | Its control |
|---|---|---|---|---|
| `vanilla` | none | shared | `had_r8` | `add_r8` vanilla |
| `si_sd_replay` | SI + SD + replay | shared | `had_r8` | `add_r8` si_sd_replay |
| `merge` | none | merged | `had_r8` | `add_r8` merge |
| `si_sd_replay_merge` | all three | merged (paper's reference) | `had_r8` | `add_r8` si_sd_replay_merge |

The `add_r8` runs are Sathvik's (`--tier base`); section 7 explains why you need them and what to do without them.

**Secondary (explanatory, not used to pick a winner):** realized update rank (spectra of the trained
`dW`), forgetting, immediate acquisition, GPU-hours, peak memory; optionally `had_r2` / `had_r4`
against `add_r2` / `add_r4` (`--tier had_ranks`, controls from the sparse owner's `ranks` tier).

**Claim we cannot make** (spec 6.3, 12): with ranks capped at 8, a hadamard win cannot be
attributed to the multiplicative *structure* rather than to its higher update rank. Report realized
rank next to every retention number.

## 2. The cluster

| | Grid 2 (this one) |
|---|---|
| Login / submit | `login2` (has internet) |
| Partition | `gpu` (no account flag) |
| GPUs | `a100` (40 or 80 GB), `l40s` (48 GB), `v100` (no bf16: **not usable**); `h100`/`h200` not in our QoS |
| Limit | QoS `4gpu_tier`: 4 GPUs of a type at once per user; extra jobs wait in the queue |
| Driver | 580.159 (checked on A100 and L40S nodes): the pinned CUDA 13 torch 2.11 wheel works |
| Disk | `/exp/$USER` NFS (about 40 GB free when checked); `/scratch` is root-only; node-local `/tmp` has about 120 GB free |

`slurm/run_coe.sbatch` asks for one A100 by default. Use L40S when A100s are busy with
`--gres gpu:l40s:1`. Use the same GPU type for a hadamard run and its additive control where
possible, because timings are a reported result. Jobs write to node-local `/tmp`, then copy back
to `runs/` everything under 500 MB: results, logs, manifests and shared-run adapters. Merged runs
save a ~3.4 GB model per task, which is not copied back.

## 3. One-time setup (login node)

```bash
cd /exp/$USER/NLP_proj/Non-additive-LoRA-analysis-
bash scripts/setup_coe.sh       # env at /exp/$USER/envs/composecl, upstream pin, model prefetch, tests
export PATH=/exp/$USER/envs/composecl/bin:$PATH    # every command below uses this python
mkdir -p logs
```

All commands below run from the repo root and print the `sbatch` lines without submitting. Add
`--submit` to queue the jobs. Every planner call needs `--platform coe --model qwen3-1.7b`, because
the planner's default model is still the paper's 4B.

## 4. Phases (no phase starts until the gate before it passes)

### Phase 0: smoke (4 jobs, every item, 2 tasks, Symbol-QA)

```bash
python scripts/make_grid.py --tier had_smoke --platform coe --model qwen3-1.7b --submit
squeue -u $USER;  tail -f logs/sym-had_r8-*.out
python scripts/peak_memory.py runs --newest 8       # also tells whether hadamard fits a 20 GB slice
```

This runs `had_r8` and `add_r8` with `si_sd_replay` and `si_sd_replay_merge`. Hadamard is tested on its
two risky code paths: the teacher adapter and the dense branch during replay generation and
evaluation (shared), and `merge_and_unload` through the bridge's hadamard `get_delta_weight` (merged).
The additive twins run the same jobs on the same GPU type. That gives the **cost comparison on
identical hardware**, which cannot come from the base runs on other clusters. Submit with one `--gres`
(the default A100) so all four jobs get the same GPU type, and check the `nvidia-smi` line at the top
of each log.

**Gate:** all four finish with `results.json`, and the hadamard logs show `Installed experimental
PEFT operator: hadamard`. `checkpoints/seed_41/train_timing.json` and `stages.jsonl` give real
times. Report the hadamard / additive ratio and compare it with the planner's guess (2.5x per step,
4x in generation, `OPERATOR_COST` in `make_grid.py`).

### Phase 1: pilot gate (1 job)

```bash
python scripts/make_grid.py --tier had_pilot --scale tiny --platform coe --model qwen3-1.7b --submit
python scripts/aggregate.py --root runs --output results/hadamard.csv
```

`had_r8`, vanilla, Symbol-QA report subset, at the paper's 5e-4: the same pilot the base gets.
**Gate:** `immediate_acquisition` (accuracy on the task just trained) is clearly above zero. If it is
near zero, do not change the rate here: that is what phase 2 is for, and it runs on tasks that are
never reported.

### Phase 2: learning rate (12 jobs, dev tasks 50 to 54, never reported)

```bash
python scripts/make_grid.py --tier had_lr --scale tiny --datasets all --platform coe --model qwen3-1.7b --submit
python scripts/pick_lr.py runs                       # look at the "hadamard r8" family line
```

Hadamard gets the **same grid as every other arm** (spec 7.4): 5e-4 and 1e-3, vanilla and
si_sd_replay, 3 datasets, seed 41. A test pins this to the base's and sparse's `lr` tier. If 1e-3 wins
by more than the 0.02 tie width, `pick_lr.py` prints the next rate to try. Add it and pick again,
repeating while the top rate keeps winning:

```bash
python scripts/make_grid.py --tier had_lr --lrs 2e-3 --scale tiny --datasets all --platform coe --model qwen3-1.7b --submit
python scripts/pick_lr.py runs
```

The same rule applies to every operator, so hadamard gets more rates only if the data shows it needs
them. Tell the team when you extend.

**Acquisition gate (added 2026-12-03, section 8).** `pick_lr.py` will not pick a rate whose pooled
immediate acquisition is below 0.10 (`MIN_ACQ`). If no rate passes, it prints "no pick" and asks to
extend upward; if only the highest rate passes, it picks it and still asks to extend. For arms that
learn at the team rates (additive got 0.91 in the smoke test) this changes nothing. Since the rebase onto
the team's `main` (2026-12-05) the gate is **opt-in**: pass `--min-acq 0.10` (the watcher does).
Without it `pick_lr.py` gives the team rule unchanged, so merging this branch changes no one's pick.

**Per method, and merged settings get their own sweep (team amendment, spec 7.4 on a100-lane).** Pick
each shared method separately, and run a merged dev sweep for the merged settings, as the base did:

```bash
python scripts/pick_lr.py runs --min-acq 0.10 --methods vanilla
python scripts/pick_lr.py runs --min-acq 0.10 --methods si_sd_replay
python scripts/make_grid.py --tier had_lr_merged --lrs 5e-4 1e-3 2e-3 5e-3 1e-2 2e-2 --scale tiny \
    --datasets all --platform coe --model qwen3-1.7b --skip-done --submit
python scripts/pick_lr.py runs --min-acq 0.10 --methods merge
python scripts/pick_lr.py runs --min-acq 0.10 --methods si_sd_replay_merge
```

Queuing all six rates at once matches how the team queued both base rates; the pick is still made
only from dev runs and by the same stepwise rule.

### Phase 3: main grid (24 jobs)

```bash
# one setting at a time, each at its own pick
for m in vanilla si_sd_replay merge si_sd_replay_merge; do
  python scripts/make_grid.py --tier hadamard --methods $m --lrs <pick for $m> --scale tiny \
      --datasets all --platform coe --model qwen3-1.7b --skip-done --submit
done
# optional, if hours allow: smaller factor ranks
python scripts/make_grid.py --tier had_ranks --lrs $LR --scale tiny --datasets all \
    --platform coe --model qwen3-1.7b --skip-done --submit
```

Phase 3 stays on A100 (the template default). The planner refuses a non-A100 `--gres` for the
`hadamard`, `had_ranks`, `had_smoke` and `base` tiers on `--platform coe`, so cost numbers stay on one
GPU type (section 8). `--skip-done` makes resubmission safe after failures. A merged job keeps no checkpoints after
scoring, so a failed merged job is simply rerun.

### Phase 4: analysis

```bash
# the primary comparison: per item, per setting, pooled over datasets and seeds
python scripts/compare_paired.py runs --variant hadamard:8 --variant-lr <had rate> \
    --control additive:8 --control-lr <add rate> --csv results/had_vs_add_final.csv
python scripts/compare_paired.py runs --variant hadamard:8 --variant-lr <had rate> \
    --control additive:8 --control-lr <add rate> --metric immediate
python scripts/realized_rank.py runs/*/vanilla/hadamard/r8_all_qwen3-1.7b-base_T5_n6*/seed_41 \
    runs/*/vanilla/additive/r8_all_qwen3-1.7b-base_T5_n6*/seed_41 --tasks 4 --layers 0 13 27
python scripts/aggregate.py --root runs --output results/comparison.csv
```

* **Retention (primary):** `compare_paired.py` pairs every report item across the two arms, using
  upstream's per-item `correct` flags. For each setting it gives the hadamard-minus-additive
  difference in points, per dataset and pooled, with a 95% bootstrap interval over items. It also
  gives wins, ties and losses, and each arm's wall-clock hours and peak memory (spec 6.5). It refuses
  to pair runs over different item sets, and asks you to choose when a cell has runs at more than one
  learning rate. A difference whose interval includes 0 is not a result (spec 12).
* **Realized rank:** `realized_rank.py` rebuilds each module's `dW` from the saved adapter with the
  training algebra and reports numerical, 90%/99%-energy, effective and stable rank. It works for
  **shared** runs only, because merged runs do not keep per-task adapters. Expect hadamard's
  numerical rank to be far above 8. The interesting number is the *energy* rank: if 99% of the
  energy sits in a few directions, the "full rank" advantage is nominal.
* **Cost:** quote the phase-0 pairs (same GPU type). `compare_paired.py`'s cost columns for the main
  grid are meaningful only when both arms ran on the same hardware.

## 5. Hadamard-specific risks

| Risk | Why | What the pipeline does |
|---|---|---|
| **Learning-rate scale** | `W ⊙ BA` multiplies every update entry by the matching weight. Adam's step size does not depend on the gradient's scale, so per step hadamard moves `W` by about mean `|W|` times what additive moves it (section 6). At the team rate it may barely learn in 10 steps. | `had_pilot` checks it. `had_lr` uses the team grid, and `pick_lr.py` asks for higher rates only when the top one wins, under the same rule as every operator. |
| Slow forward | The bridge builds the dense `W ⊙ BA` for all 196 adapted matrices on every forward, including every decoding step in replay generation and evaluation of **shared** runs. Merged runs are evaluated on merged weights. | It is a cost result. Read the smoke timings first. If shared evaluation is too slow, ask before changing the shared bridge: caching `dW` in no-grad evaluation is a possible fix. |
| Merged hadamard compounds | After a merge, the next task's `W` is the merged weight, so task `t`'s update scales with the weights left by tasks before it. That is how the operator is defined here (`W` = weight at task entry), and it differs from shared hadamard. | Report merged and shared separately; never compare across allocations. |
| Base runs on another cluster | The primary comparison needs `add_r8` at its own picked rate | Section 7 |
| Disk | Merged models are 3.4 GB per task | They stay in node-local `/tmp` and are deleted. Only shared runs keep adapters (about 35 MB per task). |

## 6. Numbers (estimates unless marked)

| Tier | Jobs | Estimated A100-h |
|---|---|---|
| `had_smoke` (hadamard + additive twins) | 4 | 0.5 |
| `had_pilot` | 1 | 0.1 |
| `had_lr` (team grid; + 6 jobs per extra rate) | 12 | 2.8 |
| `hadamard` | 24 | 5.3 |
| `had_ranks` (optional) | 24 | 5.7 |
| `lr --arms add_r8` + `base` (only without Sathvik's runs, section 7) | 12 + 24 | 1.2 + 2.5 |

The required tiers come to about 9 A100-hours (13 with Sathvik's base reproduced here). With 4 GPUs at
once, that is roughly 3 to 4 hours of wall-clock if the queue is free. The planner assumes hadamard
costs 2.5x additive per training step and 4x in generation; the smoke job replaces these guesses with
measurements.

**Weight scale (measured):** mean `|W|` over the 196 adapted matrices of Qwen3-1.7B-Base is **0.027** (per module 0.024 to 0.029). So per Adam step, hadamard changes each weight about 1/37 as much as additive at the same rate: at 5e-4 it behaves roughly like additive at 1.4e-5. That makes it the operator most likely to want a higher rate. The pipeline still starts it on the team grid and extends only on evidence, so it gets no tuning head start. The factor `A` is updated at the same rate too, so very high rates can destabilize training: watch the loss in the logs of extended sweeps.

## 7. Why you need Sathvik's runs, and what to do without them

**Why.** The project asks one question per operator (spec 3): with everything else fixed, does this
update rule change how much the model forgets? A hadamard score on its own says nothing: 40%
retention could be good or bad depending on what plain LoRA gets on the same 90 items. The answer
is always a *difference* against additive rank 8 (`add_r8`), under the same setting, items, seeds,
recipe and evaluation. Every other operator is compared against the same `add_r8` runs, which is
what makes the operators comparable with one another. Sathvik owns those runs: additive rank 8 in all
four settings, after its own learning-rate sweep on the same team grid, picked per method (PICKED_LR in `scripts/grid_coverage.py`, a100-lane: shared 5e-4 both methods; merged 5e-4 merge, 1e-3 si_sd_replay_merge, as of Dec 4).

What a valid control needs, matching your hadamard cell for cell:

| Must match | Where it is fixed |
|---|---|
| Dataset, the same 30 report items, task order, horizon (5 tasks x 6 items) | `data_subsets/`, run path `_T5_n6` |
| Setting (`vanilla`, `si_sd_replay`, `merge`, `si_sd_replay_merge`) | `--methods`; never pair shared with merged |
| Seeds 41 and 42 | planner |
| Backbone Qwen3-1.7B-Base, rank 8, alpha 16, the seven target modules | planner, `run_experiment.py` |
| Recipe (10 epochs, batch 8, length 384, AdamW, warmup) and upstream `evaluate.py` | `run_experiment.py` |
| Learning rate chosen by the same rule on dev tasks 50 to 54 | `lr` tier + `pick_lr.py` |

**With Sathvik's runs.** Copy his finished run folders into your `runs/` tree with the same relative
paths, `runs/<dataset>/<method>/additive/r8_all_qwen3-1.7b-base_T5_n6[_lr<rate>]/seed_<s>/`.
Only `manifest.json`, `stages.jsonl` and `results/` are needed, not checkpoints. Then run
`compare_paired.py` with `--control-lr` set to the base's picked rate. It refuses mismatched item sets.
Check that the same pinned upstream commit and `requirements.txt` were used (the base's `manifest.json` and
logs show the commit and model).

**Without them** (pick one, in this order):

1. **Reproduce the base here** (recommended; about 3.7 A100-hours, estimate). Run the base's exact tiers:
   ```bash
   python scripts/make_grid.py --tier lr --arms add_r8 --scale tiny --datasets all --platform coe --model qwen3-1.7b --submit
   python scripts/pick_lr.py runs        # the "additive r8" line; extend with --lrs exactly as for hadamard
   python scripts/make_grid.py --tier base --lrs <add rate> --scale tiny --datasets all --platform coe --model qwen3-1.7b --submit
   ```
   This is the same control by construction: same planner, same run paths, same rule for the rate.
   It also puts both arms on the same hardware, which makes the cost comparison valid for the whole
   grid, not just the smoke pairs. When Sathvik's runs arrive, compare his `add_r8` with yours as a
   cross-cluster check. The paired difference should be within noise; if it is not, report it.
2. **Share instead of duplicate.** Send Sathvik your runs, or have one person run `--tier base` for
   everyone, to avoid the team computing the base twice (spec / research plan: "share one set of
   additive baselines"). If your copy is the one the team uses, tell them it was run on the grid 2
   grid.
3. **What not to do.** Don't compare against the paper's numbers: they are 100 tasks on Qwen3-4B at
   rank 32, a different quantity. Don't use another teammate's additive runs at a different rank
   (`add_r2`/`add_r4` are only the controls for `had_ranks`). Don't use an `add_r8` at a rate picked
   differently from hadamard's. Without a matched control, hadamard results are descriptive only:
   learning curves, realized rank and cost, with no retention claim.

Until a control exists you can still run phases 0 to 3. Phase 0 already contains matched additive
twins for the cost comparison.

## 8. Decision log

**2026-12-03: team-grid LR sweep failed the acquisition check; sweep extended upward.**

* Phase 0 (smoke, Symbol-QA, 2 tasks, 5e-4): `add_r8` immediate acquisition 0.91, `had_r8` 0.00 in
  both settings. The phase-1 pilot was not run separately; the smoke result already failed its gate.
* Phase 2 (`had_lr`, 12 jobs, 5e-4 and 1e-3): immediate acquisition 0.00 in every cell except
  `real_qa vanilla` at 1e-3 (0.10). Pooled retention 0.000 vs 0.013, which the old rule scored as a
  tie and resolved to 5e-4: a rate at which hadamard learns nothing.
* Not a bug: the operator installs (`Installed experimental PEFT operator: hadamard`) and training
  loss falls, slowly (Symbol-QA vanilla 1e-3: ce 5.96 -> 5.33 over 10 epochs, 10 optimizer steps
  per task). This matches the weight-scale estimate in section 6 (about 1/37 of additive's step).
* **Decision:** add the acquisition gate above to `pick_lr.py` for every arm, and extend `had_lr` to
  2e-3, 5e-3 and 1e-2 (18 jobs). 1e-2 is about where hadamard's per-step change matches additive at
  5e-4. Watch `ce=` in the 1e-2 logs for divergence, since `A` gets the same rate.
* Final `had_lr` result (all 12 jobs): pooled retention 0.000 / 0.011, acquisition 0.000 / 0.017
  at 5e-4 / 1e-3; `pick_lr.py` gives no pick. Extension submitted 2026-12-03 as jobs
  1374925 to 1374942.
* Phase 3 does not start until `pick_lr.py` names a rate that passes the gate.
* **Open:** the team has to agree to the gate, since it bends the shared extension rule
  (spec 7.4). Joy needs to know, because every comparison against his `add_r8` runs depends on it.

**2026-12-03: extended LR sweep moved to L40S; cost tiers pinned to A100.**

* Of jobs 1374925 to 1374942, four ran on A100 before the change (1374925 to 1374928: Symbol-QA vanilla at
  2e-3, 5e-3 and 1e-2, and Symbol-QA si_sd_replay at 2e-3). The 14 still pending (1374929 to 1374942) were switched to
  `gpu:l40s:1` with `scontrol update`, because A100s were slow to come up.
* Why this does not affect results: both GPUs run bf16 with the same code. Different kernels can
  flip an occasional item (about 3 points in one 30-item cell), which is within seed noise and far
  below the gaps the gate and the 0.02 tie width act on. The LR sweep reports no cost, and its
  timings are not used. The GPU type of each run is in the `nvidia-smi` line at the top of its log.
* Phase 3 and the other cost-reported tiers stay on A100: `make_grid.py` (`A100_ONLY_TIERS`,
  `check_gres`) refuses a non-A100 `--gres` for them on `coe`, and a test pins it.

**2026-12-03: automatic hand-off from the LR sweep to phase 3.**

* `slurm/watch_lr.sbatch` (job 1375061, CPU partition) waits on the extended sweep (1374925 to 1374942,
  `afterany`). Its log is `logs/watch-had-lr-1375061.out`. It then does one of four things:
  * a sweep job did not complete: it stops and reports.
  * `pick_lr.py --json` asks to extend: it submits `had_lr` at that rate on L40S and stops.
    Phase 3 is not submitted, so after that run `pick_lr.py` (or submit the watcher again).
  * a rate passes the gate with no extension asked: it submits `--tier hadamard --lrs <pick>`
    on A100 (the planner enforces A100).
  * neither: it stops and reports.
* It acts at most once and never chains itself, so a person reviews each further step.
* Partial results when it was submitted (Symbol-QA only at the new rates): acquisition 0.63 at 5e-3
  and 1.00 at 1e-2. If that holds, the likely outcome is "pick 1e-2, extend to 2e-2", which means
  one more sweep round rather than phase 3.
* To resubmit after an extension:
  `sbatch --dependency=afterany:<ids> --export=ALL,SWEEP_JOBS=<ids colon-separated>,REPO=$PWD slurm/watch_lr.sbatch`.

**2026-12-03 23:50: the watcher extended the sweep to 2e-2.** All 18 jobs completed. Pooled retention
was 0.389 at 5e-3 and 0.461 at 1e-2, and acquisition 0.661 and 0.889. So 1e-2 won outright as the
highest rate tried, and the watcher submitted `had_lr` at 2e-2 on L40S (jobs 1376066 to 1376071).
Phase 3 has not been submitted. The 1e-2 losses converged cleanly (no NaN).
Bug found and fixed afterwards: job ids in `--export` were comma-separated, so the watcher checked
only 1374925. It now takes colon-separated ids. This decision stands: sacct confirms all 18 completed.
**2026-12-03 ~23:55: second watcher queued (job 1376075)** on the 2e-2 jobs (1376066 to 1376071,
colon-separated ids, so it checks all six). Its log is `logs/watch-had-lr-1376075.out`. If 1e-2 still
wins it submits phase 3 at 1e-2 on A100. If 2e-2 wins it submits a 4e-2 extension and stops.

**2026-12-04 00:44: LR picked, phase 3 submitted.** The 2e-2 round completed (6/6). Pooled retention:
5e-3 0.389, **1e-2 0.461**, 2e-2 0.411. Acquisition: 0.661, 0.889, 0.944. 2e-2 learns slightly more
but retains less, so **hadamard's rate is 1e-2** (20x the paper's 5e-4). Watcher 1376075 submitted phase 3
(`--tier hadamard --lrs 0.01`, report tasks, seeds 41 and 42, all four settings) on A100: jobs
1376149 to 1376172. The merged settings use the shared pick, as for every arm.

**2026-12-04: phase 3 complete; waiting on the additive control.** All 24 jobs (1376149 to 1376172)
COMPLETED on A100 between 00:56 and 01:55, each with `results.json`. Hadamard r8 at 1e-2, mean over
3 datasets x 2 seeds (descriptive only, no control yet):

| Setting | Final retention | Immediate acquisition |
|---|---|---|
| vanilla | 0.44 | 0.96 |
| si_sd_replay | 0.38 | 0.70 |
| merge | 0.46 | 0.94 |
| si_sd_replay_merge | 0.66 | 0.74 |

* Real-QA retains far better (0.40 to 0.97) than Symbol-QA and LLM-QA (0.20 to 0.67).
* Replay settings lower acquisition to about 0.70: worth checking against `add_r8` under replay
  before reading it as a hadamard effect.
* `runs/` holds no `add_r8` at `_T5_n6` (only the phase-0 `_T2` twins), so `compare_paired.py` cannot
  run yet. Next: Joy's runs or the section 7 reproduction, and the team's sign-off on the gate.
* Realized rank started: `slurm/realized_rank.sbatch` (job 1378535, CPU) over the 12 shared runs
  (vanilla and si_sd_replay, 3 datasets, seeds 41 and 42), `--tasks 4 --layers 0 13 27`. It writes
  `realized_rank.json` into each run dir; the summary is in `logs/realized-rank-1378535.out`. Run the same
  scope on `add_r8` once it exists.
* Realized rank result (job 1378535, done in 5 min): after task 4, hadamard's dW is full rank in
  practice, not just nominally. Numerical rank is 0.99 to 1.00 of min(shape) in every module. The 99%
  energy rank is 0.66 to 0.90 of full (MLP 0.90, q/o 0.66 to 0.70), and the 90% energy rank is 0.36 to 0.61.
  The update is spread out, not concentrated in a few directions. Stable rank 40 to 280 means the top
  direction still stands out, most in q_proj and k_proj. The same pattern holds across datasets and
  seeds; replay runs are slightly lower (99% energy ~1425 vs ~1440 averaged).
  Compare with `add_r8` (capped at 8) once it exists.

**2026-12-05: aligned with the team branches; rates re-picked per method; reruns submitted.**

* Rebased onto the team's `main` (Joy's moment-gated PR #3), on branch `hadamard`. Conflicts in
  `make_grid.py`, `pick_lr.py` and `test_pick_lr.py` kept both sides. The acquisition gate became
  opt-in (`--min-acq`, default off); the watcher passes `--min-acq 0.10`. `make_grid.py` gained
  `--methods` (same as Joy's slice-lane branch) and the `had_lr_merged` tier. 152 tests pass.
* Corrections from the team branches: Sathvik owns the `add_r8` base (not Joy, who took
  moment-gated). The rate is picked per arm family **and per method**, and merged settings get their own
  dev sweep (the base's merged picks come from merged dev runs). Only the full A100s on grid 1 and on the A100 partition
  (SXM4-80GB) share the team's table; a new GPU type needs `parity_check.py` first. Grid 2's GPUs are
  A100-PCIE-40GB.
* Per-method picks on the existing dev runs (`--min-acq 0.10`): **vanilla 5e-3** (0.478 vs 0.433 at
  1e-2), **si_sd_replay 1e-2** (ties 2e-2 at 0.489; the lower rate is kept). Phase-3 si_sd_replay runs stand. Vanilla
  is rerun at 5e-3. The merged phase-3 runs at 1e-2 wait for the merged dev sweep's picks.
* Without the gate the team rule would stop si_sd_replay at 5e-4 (0.000 vs 0.000 retention is a tie),
  where hadamard learns nothing. Sathvik's base has the same issue (anchored add_r8 acquisition 0.03 to 0.47
  at 5e-4; its pick was a tie resolved to 5e-4). Raise this with him.
* Unchanged and already consistent: package versions equal `requirements.lock.txt`, upstream
  revision 6139ba35, run-folder layout, data subsets, seeds, and the hadamard bridge path (untouched by PR #3).
* Submitted 2026-12-05 on A100 (from this branch):
  * parity, grid 2 side: `add_r8` vanilla 5e-4 seed 41, 3 datasets, jobs 1381617 to 1381619. Compare with
    Sathvik's matching cells: `python scripts/parity_check.py <his results.json> <ours>` (from a100-lane;
    vanilla runs should be bit-identical, so no `--tolerate-answers`).
  * vanilla rerun at 5e-3: jobs 1381620 to 1381625 (`_lr0.005`). Then rerun `slurm/realized_rank.sbatch`
    with `RUNS` set to these run dirs.
  * merged dev sweep (`had_lr_merged`, 6 rates x 2 settings x 3 datasets): jobs 1381626 to 1381661. Then
    pick with `--methods merge` and `--methods si_sd_replay_merge` and rerun merged phase 3 per pick.
  * Waiting on Sathvik: his `add_r8` result folders and parity reference cells, a decision on the gate,
    and hadamard's entries in `PICKED_LR` (on his branch).

**2026-12-05 evening: all 45 jobs completed** (1381617 to 1381661, each with `results.json`).
* Merged dev sweep, `--min-acq 0.10`: `merge` 2e-2 wins (0.456 vs 0.356 at 1e-2); `si_sd_replay_merge` 2e-2 wins
  (0.844 vs 0.667). Both are the top rate and win by more than 0.02, so `pick_lr.py` asks to extend to 4e-2.
  Under the team rule without the gate, both settings would have stopped at 5e-4 (0.000 vs 0.000 is a tie).
* Vanilla report runs at 5e-3: retention 0.406 and acquisition 0.833, vs 0.444 and 0.961 at 1e-2. The rate stays 5e-3: it is
  chosen on dev tasks only, and report-task results never move it (spec 7.4).
* Parity, grid 2 side, is done (add_r8 vanilla s41: Symbol 0.200, LLM 0.200, Real 0.667); the
  comparison waits for Sathvik's reference cells. Realized rank on the 5e-3 vanilla runs: job 1382216.

**2026-12-07: parity passed; rebased onto main (PR #11); merged extension and mid scale submitted.**

* Main now carries Sathvik's runs (`runs/sparse/{tiny,mid}`), `docs/RESULTS.md` and `scripts/results_table.py`,
  which already has empty Hadamard rows. Every arm is now also run at **mid scale** (every item, 5 tasks),
  because the tiny scale misled for sparse (RESULTS.md section 1).
* **Parity, grid 2 A100-PCIE-40GB against Sathvik's full A100s: identical.** `parity_check.py` on add_r8
  vanilla seed 41, all three datasets: accuracy matrix, summary metrics and 150 of 150 generated answers the
  same. Grid 2 runs can share the team's tables.
* Rebased onto `origin/main` 11d60fa. Conflicts in `pick_lr.py` and `test_pick_lr.py` kept both sides
  (main's per-method printout and the opt-in gate). 210 tests pass. Hadamard's shared picks are in
  `PICKED_LR` (`grid_coverage.py`): vanilla 5e-3, si_sd_replay 1e-2.
* Tiny preview with `results_table.py runs/sparse/tiny runs`: vanilla 40.6 vs base 34.4, **+6.1 [+1.1, +11.7]**
  (16/159/5); anchored 37.8 vs 32.2, +5.6 [-0.6, +12.2]. Against the base at 1e-3 the anchored gap is
  -1.7 [-8.9, +6.1] (the base's rate sensitivity again) and vanilla +16.1. Wait for mid before claiming either.
* Submitted on A100: merged dev sweep at 4e-2 (jobs 1394317 to 1394322) and the mid grid, vanilla 5e-3 and
  si_sd_replay 1e-2, 3 datasets x 2 seeds (1394323 to 1394334; time limits raised to 3 h and 4 h by hand,
  since the planner's 1 h guess does not cover hadamard's dense forward in mid-scale evaluation).
  Realized rank of add_r8 (vanilla s41, local adapters): job 1394339.
* Realized rank of add_r8 (job 1394339, vanilla s41, after task 4, layers 0/13/27): numerical rank 8.0,
  90%/99% energy rank 4.2-4.6 / 7.4-7.6, effective 6.3-6.6, stable 1.9-2.2. Hadamard at 5e-3 on the same
  scope (job 1382216): numerical ~1750, 99% energy ~1430-1440, stable ~140. The rank gap that H1 needs is
  there: roughly 190x by 99%-energy rank and 65x by stable rank.

**2026-12-07 evening: merged rate picked; mid scale complete.**

* 4e-2 merged sweep (1394317 to 1394322): pooled retention collapses (merge 0.200, si_sd_replay_merge 0.133;
  2e-2 gave 0.456 and 0.844). **Merged pick 2e-2 for both settings**, sweep ends. In `PICKED_LR`.
  Merged report grid at 2e-2 submitted: jobs 1396779 to 1396790.
* Mid grid (1394323 to 1394334), all 12 complete on A100 (vanilla 3.5 to 8.5 min, anchored 18 to 37 min).
  Against Sathvik's mid base (`results_table.py runs/sparse/mid runs --scale mid`):
  * vanilla 53.4 vs 36.7: **+16.7 [+14.7, +18.7]** (413/2034/53); forgetting 51.0 vs 70.3, acquisition 94.2
    vs 92.9; every dataset ahead (Symbol 31.6 vs 22.6, LLM 42.9 vs 30.0, Real 85.6 vs 57.4); seed gap 3.5.
  * si_sd_replay 58.3 vs 71.0: **-12.7 [-15.3, -10.1]**, and -16.8 against the base at 1e-3. Forgetting is
    lower (19.0 vs 26.6) but acquisition is 72.7 vs 92.3: under anchoring hadamard learns less per task.
    The 1e-2 pick was made at 10 steps per task; mid has about 130, so a rate check (as Table 1c did for
    sparse) is the obvious next run. It is a sensitivity check, not a re-pick.
* Anchored mid rate check submitted: si_sd_replay at 5e-3, 3 datasets x 2 seeds, jobs 1397017 to 1397022
  (2 h limit; the 1e-2 runs took 18 to 37 min). Sensitivity only: the reported rate stays the dev pick 1e-2.

**2026-12-07 night: all runs done; results written up for the team.**

* Merged report grid at 2e-2 (1396779 to 1396790) and the anchored mid rate check at 5e-3 (1397017 to 1397022)
  completed. Tiny merged: vanilla +4.4 [-1.1, +10.6], anchored **+19.4 [+11.1, +27.8]** (6 of 6 runs ahead).
  Mid anchored at 5e-3: 73.8, +2.8 [+0.5, +5.0] over the base at 5e-4 and -1.4 [-3.6, +0.9] against it at
  1e-3; +15.4 over the 1e-2 pick. The pick stays 1e-2 in the tables; the 5e-3 result is reported beside it.
* Rebased onto `runs-sparse` (Sathvik's newer RESULTS.md; conflict in `PICKED_LR` kept both his
  moment-gated entry and ours). Packaged 145 runs into `runs/hadamard/` (small JSON, repo-relative paths;
  `runs/hadamard/README.md`); the picks and every table number reproduce from the packaged copy.
  RESULTS.md: Hadamard rows in sections 1 to 7 and in the generated tables; spec 7.1 entry.
