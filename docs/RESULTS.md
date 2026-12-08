# Results

Where the experiments stand, as of Dec 7. Qwen3-1.7B-Base, three datasets (Symbol-QA, LLM-QA, Real-QA), seeds 41 and 42, ranks at most 8. The question is whether any non-additive LoRA update operator keeps more of what it learned than additive LoRA (spec section 2, H1 to H3). The spec ([PROJECT_SPEC.md](PROJECT_SPEC.md)) has the protocol and the run-by-run narrative in section 7.1; this file holds the numbers.

**Owners.** Sparse decomposition and the additive controls: Sathvik Napa. Orthogonal: Manikrishneshwar Sasidhar. Moment-gated: Joy Bhalla. Multiplicative (Hadamard): Ryan Binder. Polynomial: Uday Yadav, no results yet.

## 1. Summary

1. **Apart from multiplicative (point 8), no operator with results beats the additive r = 8 base in its own allocation class**, at either scale, with one cell to watch: the balanced router at g = 1 under vanilla training at mid scale reads +3.5 [+2.0, +5.1] over the base at 5e-4, all of it Real-QA there (69.2 against 57.4), and the same arm is 17 points below the base under anchored training. It is not a rate artifact. The vanilla base is worse at 1e-3 (31.4 against 36.7, -5.2 [-6.7, -3.8]) and flat below 5e-4 (36.8 at 2.5e-4, +0.1 [-1.5, +1.7]); the balanced g = 1 arm is flat too (-0.4 [-2.0, +1.1]) and reads +3.0 [+1.3, +4.8] over the base at 2.5e-4, where the gain is spread over Real-QA (+4.2) and LLM-QA (+5.1) and not Real-QA alone. What stays open is two seeds, intervals that count test-set noise only, and the anchored result. Elsewhere, where an arm looks better, the cause so far has been a mismatched learning rate or the tiny scale's noise.
2. **Sparse decomposition (shared LoRA).** At mid scale it ties the base under vanilla training (+1.1, 0.0 and -1.3 points for g = 1, 2, 4; all intervals include zero) and is 6 to 18 points below it under anchored training (all intervals exclude zero). At the same active rank it beats dense additive under vanilla (+2.3 to +5.8) and does not under anchored (tie at g = 1 and 2, behind at g = 4 and for g = 2 with two groups). H3 is not supported.
3. **The tiny scale can mislead.** Sparse arms look level with or above the base under anchored training at tiny scale (up to +7.8), and that gap is the base's learning rate: the anchored base reads 32.2 at 5e-4 and 39.4 at 1e-3 at tiny scale, and 71.0 and 75.1 at mid scale. The base's rate sensitivity is as large as the effects being measured.
4. **Two groups of rank 2 against one group of rank 4** (same active rank 4), anchored: +3.2 [+1.2, +5.3] at mid scale and +5.0 [+1.1, +9.4] at tiny scale. Under vanilla training the two are level (+0.5 [-1.1, +2.0] at mid, +1.7 [-1.7, +5.0] at tiny). Neither beats the base (vanilla at mid: -0.8 [-2.3, +0.6]).
5. **A load-balanced router balances usage and mostly does not raise retention** (mid). Anchored, against the plain router: +0.3, -5.7 and -3.3 points for g = 1, 2, 4. Vanilla: +2.4 [+0.9, +4.1] at g = 1, whose plain router is the most uneven (entropy 0.69 and a dead group in 67% of modules, against 0.94 and 9% balanced), and level at g = 2 and 4 (-0.1 and +0.8). The g = 1 gain is one cell and comes from Real-QA. Mostly a negative result.
6. **Orthogonal (merged, tiny only).** 16 to 17 points below additive r = 8 under both vanilla and anchored training, and also below the parameter-matched additive r = 4 (-11 and -7). Anchored orthogonal forgets less, but only because it learns less. No mid-scale runs.
7. **Moment-gated (merged).** *Vanilla* (slice lane, Joy Bhalla's runs): 14 points below additive at tiny scale (it barely learns at 10 steps per task) and 4.8 below at mid scale, almost all of it on Real-QA (-12.4). *Anchored* (full A100, mid scale, 12 runs): level with additive, 91.1 against 91.8 (-0.6 [-2.1, +0.8]). Real-QA is 3.4 below [-6.4, -0.4] (inside the base's own Real-QA seed gap of 4.8), Symbol-QA is +2.2 and LLM-QA -0.7, so replay and self-distillation absorb most of the Real-QA cost. The base keeps 91.8 here, which leaves only 8 points of headroom. Its gates differ by about 0.003 inside a module under both methods (mean 0.89 on Real-QA, 0.96 elsewhere), so it behaves as additive scaled by one number per task and does not select components. At tiny scale, anchored, it is 7.8 points below the base [-14.4, -1.1] because it learns less (immediate acquisition 62.2 against 72.8, gates near 0.58 at 10 steps per task) while forgetting the same (27.1 for both); tiny cannot judge it.
8. **Multiplicative (Hadamard, `dW = 2 (W ⊙ BA)`, shared LoRA) beats the base under vanilla training at mid scale: 53.4 against 36.7, +16.7 [+14.7, +18.7]** (question pairs 413 / 2034 / 53), ahead on every dataset (Symbol-QA 31.6 against 22.6, LLM-QA 42.9 against 30.0, Real-QA 85.6 against 57.4), with a seed gap of 3.5 points. It learns each task as well as the base (immediate acquisition 94.2 against 92.9) and forgets less (51.0 against 70.3). It is not the base's rate: the base reads 31.4 at 1e-3 and 36.8 at 2.5e-4 (+21.9 and +16.6 against those). It is also +13.2 [+11.3, +15.0] over the balanced g = 1 router (point 1). **Under anchored training it ties the base at best.** At its dev-picked rate (1e-2) it is 12.7 points below [-15.3, -10.1], because it learns less (acquisition 72.7 against 92.3). At 5e-3 (a rate check, not a re-pick) it reads 73.8: +2.8 [+0.5, +5.0] over the base at 5e-4 and -1.4 [-3.6, +0.9] against the base at 1e-3, and forgets less than any other anchored shared arm (16.0 against 26.6 for the base). At tiny scale, merged: anchored +19.4 [+11.1, +27.8] (6 of 6 runs ahead), vanilla +4.4 [-1.1, +10.6]. Its update is full rank in practice (99%-energy rank about 1,430 per module against 7.5 for additive r = 8), so with ranks capped at 8 a win cannot be credited to the multiplicative structure rather than to its higher realized rank (spec 6.3). Its rates are 10 to 40 times the paper's 5e-4 (5e-3 to 2e-2), picked with an acquisition gate that the other arms did not need (section 2).
9. **Not run:** polynomial (no results yet), multiplicative merged at mid scale, orthogonal at mid scale, the `--moment-normalize` ablation, moment-gated vanilla on a full A100 (Joy's vanilla runs are on a slice), the bias-freeze test for the balanced router, the anchored base at 2e-3, and a learned router (a design only, spec section 5.4).

Every interval below counts test-set noise only. With two seeds, the run-to-run variation of training is not in it; the seed-gap column of each Table 2 shows how far two seeds of one arm differ.

## 2. What can be compared

| Axis | Rule |
|---|---|
| **Scale** | **Tiny:** 5 tasks x 6 items per task (30 items per dataset, 90 questions), about 10 optimizer steps per task; the fixed subsets in `data_subsets/*_T5_n6_s0`, the same for every method and seed. A sanity scale, noise about 9 points. **Mid:** the same 5 tasks with every item (500 + 500 + 250 = 1,250 questions per seed), about 70 to 130 steps per task. Every team member uses these same two scales (spec section 7.1). Tiny and mid tables are never mixed. |
| **Allocation class** | **Shared** LoRA (one adapter across tasks): sparse, and multiplicative and polynomial when they land. **Merged** (each task's update folded into the weights): orthogonal and moment-gated, which require it. Each operator is compared with the additive r = 8 control of its own class (spec section 6.3), never across classes. |
| **Hardware lane** | Full A100 runs pool together after the parity check. Multiplicative ran on the HLTCOE grid's A100-PCIE-40GB; its additive r = 8 cells there are bit-identical to the team's (vanilla, seed 41, three datasets: 150 of 150 answers each), so it shares these tables. Slice runs (a 40 GB MIG slice of an A100) are kept apart. Moment-gated's vanilla runs ran on a slice; its comparison with additive stands because both ran on the same slice type. Its anchored runs need about 30 GB, so they ran on full A100s against their own additive control; the two moment-gated result sets are kept in separate tables. |
| **Learning rate** | Each arm runs at the rate picked for it on dev tasks 50 to 54. Orthogonal needs 3e-3 (it learns nothing at 5e-4); multiplicative needs 5e-3 (vanilla), 1e-2 (anchored) and 2e-2 (merged), because `W ⊙ BA` scales each update entry by `|W|` (mean 0.027), and it learns nothing at 5e-4 or 1e-3. Its picks pass an acquisition gate (`pick_lr.py --min-acq 0.10`: a rate whose immediate acquisition is below 0.10 is not eligible, and the sweep is extended while the top rate wins); without the gate, 0.000 against 0.000 would have been a tie resolved to 5e-4. The others use 5e-4 or 1e-3. The picks were made at tiny scale, so they may not be best at mid scale. |
| **Training method** | **Vanilla** (plain training) and **anchored** (`si_sd_replay`: synaptic intelligence, self-distillation and generative replay). Compared within a method only. |

## 3. Cross-method comparison

Final retention is the mean accuracy on all 5 tasks after the last task, equal-weighted over the three datasets. A negative difference means the operator is below its control.

### 3.1 Tiny scale

**Shared allocation** (Sathvik Napa and Ryan Binder; difference to the additive r = 8 base [95% CI over questions], full A100 runs, 6 runs per cell). Uday Yadav's operator belongs in this class and has no runs.

| Arm | Active rank | Vanilla % | Difference, pp | Anchored % | Difference, pp |
|---|---|---|---|---|---|
| Additive r = 8 (base) | 8 | 34.4 | reference | 32.2 | reference |
| Sparse g = 1, top-1 | 1 | 30.0 | -4.4 [-10.0, +1.1] | 37.2 | +5.0 [-3.3, +13.3] |
| Sparse g = 2, top-1 | 2 | 35.0 | +0.6 [-5.0, +6.1] | 31.1 | -1.1 [-8.9, +6.7] |
| Sparse g = 4, top-1 | 4 | 33.3 | -1.1 [-3.9, +1.7] | 35.0 | +2.8 [-3.9, +9.4] |
| Sparse g = 2, top-2 | 4 | 35.0 | +0.6 [-2.8, +3.9] | 40.0 | +7.8 [+1.1, +14.4]; **+0.6 [-5.6, +7.2] against the base at its matched rate 1e-3 (39.4)** |
| Multiplicative / Hadamard r = 8 (5e-3 vanilla, 1e-2 anchored) | full | 40.6 | **+6.1 [+1.1, +11.7]** | 37.8 | +5.6 [-0.6, +12.2]; -1.7 [-8.9, +6.1] against the base at 1e-3 (39.4) |

**Merged allocation.** Each operator against the additive r = 8 control that ran in its own result set. The three result sets differ (the controls read 42.2, 42.2 and 41.7 under vanilla), so compare differences, not levels. Orthogonal's and moment-gated's vanilla rows are read from their write-ups: there are no per-question intervals, and the paired counts are over runs (6 pairs), not questions. Moment-gated's anchored row was run in the same result trees as the control, so it has a paired interval over questions; its run counts are over the 6 dataset-and-seed pairs, like the others.

| Operator (owner) | Parameters | Setting | Final % | Control | Control % | Difference, pp | Runs better / tied / worse |
|---|---|---|---|---|---|---|---|
| Additive r = 8, merged (Sathvik Napa) | 8.72M | vanilla, 5e-4 | 41.7 | reference | - | - | - |
| | | anchored, 1e-3 | 52.2 | reference | - | - | - |
| Orthogonal r = 8 (Manikrishneshwar Sasidhar), 3e-3 | 4.14M | vanilla | 25.0 | additive r = 8 | 42.2 | **-17.2** | 0 / 4 / 2 |
| | | vanilla | 25.0 | additive r = 4 (4.36M) | 36.1 | -11.1 | 2 / 1 / 3 |
| | | anchored | 32.2 | additive r = 8 | 48.3 | **-16.1** | 2 / 0 / 4 |
| | | anchored | 32.2 | additive r = 4 | 39.4 | -7.2 | 1 / 0 / 5 |
| Moment-gated r = 8 (Joy Bhalla), 5e-4, slice lane | 8.72M | vanilla | 27.8 | additive r = 8 | 42.2 | **-14.4** (recomputed from her per-dataset values) | not reported |
| | | anchored, 1e-3, full A100 | 44.4 | additive r = 8 | 52.2 | **-7.8 [-14.4, -1.1]** (question pairs 15 / 136 / 29) | 1 / 1 / 4 |
| Multiplicative / Hadamard r = 8 (Ryan Binder), 2e-2 | 8.72M | vanilla | 46.1 | additive r = 8 | 41.7 | +4.4 [-1.1, +10.6] (question pairs 15 / 158 / 7) | 3 / 2 / 1 |
| | | anchored | 71.7 | additive r = 8 | 52.2 | **+19.4 [+11.1, +27.8]** (question pairs 47 / 121 / 12) | 6 / 0 / 0 |
| Polynomial (Uday Yadav) | | | no results | | | | |

Per dataset, vanilla merged, tiny: orthogonal 20.0 / 20.0 / 35.0 (Symbol-QA, LLM-QA, Real-QA; mean of two seeds) against additive r = 8 at 20.0 / 20.0 / 86.7; moment-gated 0.0 / 18.3 / 65.0 against additive 20.0 / 20.0 / 86.7. On Symbol-QA and LLM-QA every arm that keeps only the last task reads 20.0, so those two datasets cannot separate operators in the vanilla setting; the whole difference comes from Real-QA.

Moment-gated, anchored merged, tiny, per dataset (Symbol-QA, LLM-QA, Real-QA; mean of two seeds): 26.7 / 45.0 / 61.7 against additive r = 8 at 53.3 / 33.3 / 70.0. Symbol-QA is where it fails to learn (immediate acquisition 35.0 against 60.0); LLM-QA reads higher on one seed only (+23.3 on seed 42, 0.0 on seed 41), which is the tiny scale's noise. Its gates sit at 0.58 with 10 tracker updates per task, as Joy found under plain merging.

Multiplicative, merged, tiny (in the same result trees as the control, so with paired intervals; per dataset Symbol-QA, LLM-QA, Real-QA, mean of two seeds): vanilla 20.0 / 35.0 / 83.3 against 20.0 / 25.0 / 80.0; anchored 58.3 / 66.7 / 90.0 against 53.3 / 33.3 / 70.0. Anchored, it learns more (immediate acquisition 84.4 against 72.8) and forgets a little less (24.3 against 27.1). Its seed gaps are 12.2 (vanilla) and 10.0 (anchored), so only the anchored gap is clearly larger than the tiny scale's noise. Merged multiplicative compounds: after a merge, the next task's `W` is the merged weight, so each task's update scales with the earlier tasks' updates. It has no mid-scale merged runs.

Orthogonal, anchored: it has the lowest forgetting (0.146 against 0.264 for additive r = 8) and the lowest immediate acquisition (0.439 against 0.689). Its retention ratio (final over immediate) is 0.73, level with additive r = 8 (0.70), so it does not keep a larger share of what it learns; it learns less. Paired t-tests on final accuracy give t = -1.6 against both controls (5 degrees of freedom, p about 0.17 to 0.18).

### 3.2 Mid scale

**Shared allocation** (Sathvik Napa and Ryan Binder; full A100 runs; anchored difference to the base at its picked rate 5e-4, with the base at the matched rate 1e-3 in the last column where the arm has one, from mid Table 1c). Base: vanilla 36.7, anchored 71.0 at 5e-4 and 75.1 at 1e-3.

| Arm | Active rank | Vanilla %, difference | Anchored %, difference | Anchored difference to the base at 1e-3 |
|---|---|---|---|---|
| Sparse g = 1, top-1 | 1 | 37.8, +1.1 [-0.4, +2.6] | 53.5, -17.5 [-19.6, -15.4] | -21.6 [-23.8, -19.5] |
| Sparse g = 2, top-1 | 2 | 36.7, +0.0 [-1.5, +1.6] | 59.0, -12.0 [-14.1, -9.9] | -16.1 [-18.3, -14.1] |
| Sparse g = 4, top-1 | 4 | 35.4, -1.3 [-2.8, +0.3] | 61.6, -9.4 [-11.5, -7.4] | -13.6 [-15.6, -11.5] |
| Sparse g = 2, top-2 | 4 | 35.8, -0.8 [-2.3, +0.6] | 64.8, -6.2 [-8.3, -4.2] | about -10 (not in Table 1c) |
| Balanced router, g = 1 | 1 | 40.2, **+3.5 [+2.0, +5.1]** | 53.8, -17.2 [-19.4, -15.0] | - |
| Balanced router, g = 2 | 2 | 36.6, -0.0 [-1.6, +1.6] | 53.3, -17.7 [-19.9, -15.5] | - |
| Balanced router, g = 4 | 4 | 36.2, -0.5 [-1.9, +1.0] | 58.2, -12.8 [-15.0, -10.6] | - |
| Multiplicative / Hadamard r = 8, at its picks (5e-3 vanilla, 1e-2 anchored) | full | 53.4, **+16.7 [+14.7, +18.7]** | 58.3, -12.7 [-15.3, -10.1] | -16.8 [-19.3, -14.3] |
| Multiplicative / Hadamard r = 8, anchored at 5e-3 (rate check) | full | - | 73.8, +2.8 [+0.5, +5.0] | -1.4 [-3.6, +0.9] |

The vanilla edge of the balanced g = 1 arm is Real-QA only: 69.2 against 64.8 for the plain g = 1 router and 57.4 for the base, while Symbol-QA reads 20.2 against 22.6 and LLM-QA 31.2 against 30.0. Its seed gap is 1.6 points and its immediate acquisition (89.2) is level with the plain arm's (89.1), so it forgets less (61.2 against 64.2 and 70.3 for the base). Against the plain router at the same g it is +2.4 [+0.9, +4.1]. We checked the base's rate: under vanilla training the base at 1e-3 reads 31.4 (per dataset 21.1, 25.8, 47.4), 5.2 points [3.8, 6.7] below its 5e-4 reading, the opposite direction to the anchored base (+4.1 at 1e-3). So 5e-4 was the better vanilla base and the +3.5 stands against it; against the 1e-3 base every sparse arm would read 4 to 9 points ahead, which only shows that base is worse. We then ran the base and the balanced g = 1 arm at 2.5e-4 (12 runs; Table 1f). Both are flat below 5e-4: the base reads 36.8 (+0.1 [-1.5, +1.7] against its 5e-4 reading) and the balanced arm 39.8 (-0.4 [-2.0, +1.1]), so the lead holds at the lower rate, +3.0 [+1.3, +4.8] over the base at 2.5e-4. There it is not Real-QA alone: Real-QA +4.2 (64.6 against 60.4), LLM-QA +5.1 (34.9 against 29.8), Symbol-QA -0.3. What stays open: two seeds (the arm's seed gap is 1.6 to 1.8 points), intervals that count test-set noise only, and the anchored result, where the same arm is 17 points below the base.

**Multiplicative, mid scale** (Ryan Binder; HLTCOE A100s, parity-checked; 18 runs). *Vanilla* (5e-3) is the largest gain over the base in these results: +16.7 [+14.7, +18.7], with 413 question pairs won and 53 lost, every dataset ahead (Symbol-QA 31.6 against 22.6, LLM-QA 42.9 against 30.0, Real-QA 85.6 against 57.4), and a seed gap of 3.5 points. Acquisition is level (94.2 against 92.9), and forgetting is 51.0 against 70.3, so it keeps more of what it learns. The base is not better at another rate (31.4 at 1e-3, 36.8 at 2.5e-4; Table 1f). *Anchored* at its dev pick, 1e-2, it is 12.7 points below the base, because it learns less (acquisition 72.7 against 92.3) while forgetting less (19.0 against 26.6). That pick was made at about 10 optimizer steps per task, and mid has about 130, so we ran it at 5e-3 as a check, as Table 1c did for sparse: 73.8 (Symbol-QA 71.3, LLM-QA 75.4, Real-QA 74.6), acquisition 86.5, forgetting 16.0, a rate effect of +15.4 [+13.2, +17.7] over 1e-2. That is +2.8 [+0.5, +5.0] over the base at 5e-4 and -1.4 [-3.6, +0.9] against the base at 1e-3; its seed gap (7.7 points) is larger than either gap. The main tables keep the dev pick, so the anchored row reads -12.7; the honest reading is that anchored multiplicative ties the base when its rate suits the horizon, and falls well behind when it does not. Realized rank, after task 4 (`scripts/realized_rank.py`, layers 0, 13 and 27, vanilla): numerical rank about 1,750, 99%-energy rank about 1,430 and stable rank about 140 per module, against 8.0, 7.5 and 2.0 for additive r = 8.

**Merged allocation.** Only moment-gated has mid-scale runs; orthogonal and multiplicative have none. Moment-gated has two result sets that must not be mixed because they ran on different hardware: its vanilla runs on a slice (Joy Bhalla) and its anchored runs on full A100s (Sathvik Napa, running Joy's operator, because anchored merged runs need about 30 GB and do not fit a slice). Each has its own additive r = 8 control.

*Anchored merged, full A100* (12 runs; both arms at 1e-3; moment-gated's rate was picked on 6 anchored-merged dev runs, 0.52 against 0.24 at 5e-4; paired intervals over questions, generated in section 5 Tables 4 and 5):

| Dataset | Additive r = 8 | Moment-gated r = 8 | Difference, pp [95% CI] | Gap per seed (41, 42) | Seed gap (additive / moment) |
|---|---|---|---|---|---|
| Symbol-QA | 89.5 | 91.7 | +2.2 [-0.1, +4.5] | +3.0, +1.4 | 3.4 / 1.8 |
| LLM-QA | 93.0 | 92.3 | -0.7 [-2.7, +1.4] | +0.6, -2.0 | 2.0 / 0.6 |
| Real-QA | 92.8 | 89.4 | **-3.4 [-6.4, -0.4]** | -2.4, -4.4 | 4.8 / 2.8 |
| Mean of three | 91.8 | 91.1 | -0.6 [-2.1, +0.8] | | 3.4 / 1.7 |

Moment-gated ties the additive base. Real-QA is the one dataset whose interval excludes zero, and both seeds are below the base, but the gap is smaller than the additive base's own Real-QA seed gap (4.8 points), so it is weak evidence of a deficit. Moment-gated learns slightly more (immediate 95.3 against 94.3) and forgets slightly more (5.5 against 4.0). The base itself keeps 91.8, so a candidate has only about 8 points of headroom at this scale and cannot look much better. Under plain merging (below) the same operator was 12.4 points down on Real-QA; here replay and self-distillation absorb most of that. The gates behave as in Joy's runs (`scripts/gate_report.py` on the new gate logs): mean 0.89 on Real-QA (70 tracker updates per task) and 0.96 on Symbol-QA and LLM-QA (130), a spread of about 0.002 to 0.006 inside a module and none at the floor, so it is still additive scaled by one number per task and does not select components.

*Vanilla merged, slice lane* (Joy Bhalla; vanilla `merge` at 5e-4; 11 of 12 runs, Symbol-QA moment has seed 41 only; copied from her write-up, no paired intervals):

| Dataset | Additive r = 8 | Moment-gated r = 8 | Difference, pp | Seed gap (additive / moment) |
|---|---|---|---|---|
| LLM-QA | 31.3 | 28.8 | -2.5 | 4.2 / 2.0 |
| Real-QA | 59.4 | 47.0 | **-12.4** | 5.2 / 1.2 |
| Symbol-QA | 20.8 | 21.2 (one seed) | +0.4 | 0.8 / n/a |
| Mean of three | 37.2 | 32.3 | -4.8 | |

Moment-gated ties additive on LLM-QA and Symbol-QA (gaps inside the seed gap). On Real-QA both moment seeds are below both additive seeds, with 15 points more forgetting (65.5 against 50.5). Its gate tracker updates as designed (70 and 130 updates per task), and the gates sit at 0.89 (Real-QA) and 0.96 (LLM-QA) with a spread of about 0.003 inside a module, so there is no component selection: H2's mechanism does not occur under merging at this horizon.

## 4. Sparse decomposition at tiny scale: full tables

178 runs from `runs/sparse/tiny` and 42 multiplicative runs from `runs/hadamard/tiny`. Generated by `python scripts/results_table.py runs/sparse/tiny runs/hadamard/tiny --scale tiny`. Each arm uses its dev-picked rate. Tables 1, 1b and 1d compare sparse arms (Sathvik Napa) with the additive base and with dense additive of the same active rank. Table 4 holds the merged allocation, where moment-gated has its anchored runs; the other operators' rows, and moment-gated's vanilla row, read `-` here because their runs are not in these result trees (their numbers are in section 3.1).

### Table 1. Final retention, shared LoRA: base vs sparse decomposition

| Arm | Stored / active rank | Trainable params | Vanilla: final retention (%) | Delta vs base, pp [95% CI] | W/T/L pairs | Anchored: final retention (%) | Delta vs base, pp [95% CI] | W/T/L pairs |
|---|---|---|---|---|---|---|---|---|
| **Base** |  |  |  |  |  |  |  |  |
| Additive r = 8 (base) | 8 / 8 | 8.72M | 34.4 | reference | - | 32.2 | reference | - |
| **Sparse decomposition (stored rank 8)** |  |  |  |  |  |  |  |  |
| Sparse g = 1, top-1 | 8 / 1 | 8.72M | 30.0 | -4.4 [-10.0, +1.1] | 6/160/14 | 37.2 | +5.0 [-3.3, +13.3] | 29/131/20 |
| Sparse g = 2, top-1 | 8 / 2 | 8.72M | 35.0 | +0.6 [-5.0, +6.1] | 11/159/10 | 31.1 | -1.1 [-8.9, +6.7] | 21/136/23 |
| Sparse g = 4, top-1 | 8 / 4 | 8.72M | 33.3 | -1.1 [-3.9, +1.7] | 5/168/7 | 35.0 | +2.8 [-3.9, +9.4] | 19/147/14 |
| Sparse g = 2, top-2 (active rank 4) | 8 / 4 | 8.72M | 35.0 | +0.6 [-2.8, +3.9] | 6/169/5 | 40.0 | +7.8 [+1.1, +14.4]* | 22/150/8 |
| **Controls: dense additive at the same active rank** |  |  |  |  |  |  |  |  |
| Additive r = 1 | 1 / 1 | 1.09M | 28.3 | -6.1 [-10.6, -1.7]* | 3/163/14 | 17.2 | -15.0 [-21.7, -8.3]* | 2/149/29 |
| Additive r = 2 | 2 / 2 | 2.18M | 30.0 | -4.4 [-8.9, +0.0] | 5/162/13 | 22.8 | -9.4 [-16.1, -2.8]* | 6/151/23 |
| Additive r = 4 | 4 / 4 | 4.36M | 27.8 | -6.7 [-12.2, -1.1]* | 5/158/17 | 35.0 | +2.8 [-3.3, +9.4] | 16/153/11 |
| **Other operators (same protocol, filled when run)** |  |  |  |  |  |  |  |  |
| Multiplicative / Hadamard (Ryan Binder) | 8 / 8 | 8.72M | 40.6 | +6.1 [+1.1, +11.7]* | 16/159/5 | 37.8 | +5.6 [-0.6, +12.2] | 21/148/11 |
| Polynomial (Uday Yadav) | 8 / 8 | 8.72M | - | - | - | - | - | - |

### Table 1b. Sparse decomposition vs dense additive at the same active rank

| Sparse arm (active rank g) | Dense control | Vanilla: sparse (LR 5e-4) % | dense (LR 1e-3) % | Delta, pp [95% CI] | W/T/L pairs | Anchored: sparse (LR 1e-3) % | dense (LR 1e-3) % | Delta, pp [95% CI] | W/T/L pairs |
|---|---|---|---|---|---|---|---|---|---|
| Sparse g = 1, top-1 | Additive r = 1 | 30.0 | 28.3 | +1.7 [-2.8, +6.1] | 11/161/8 | 37.2 | 17.2 | +20.0 [+13.3, +26.7]* | 41/134/5 |
| Sparse g = 2, top-1 | Additive r = 2 | 35.0 | 30.0 | +5.0 [+0.0, +10.0] | 16/157/7 | 31.1 | 22.8 | +8.3 [+1.7, +14.4]* | 27/141/12 |
| Sparse g = 4, top-1 | Additive r = 4 | 33.3 | 27.8 | +5.6 [+1.1, +10.6]* | 15/160/5 | 35.0 | 35.0 | +0.0 [-6.1, +6.1] | 15/150/15 |
| Sparse g = 2, top-2 (active rank 4) | Additive r = 4 | 35.0 | 27.8 | +7.2 [+2.8, +11.7]* | 16/161/3 | 40.0 | 35.0 | +5.0 [+0.0, +10.6] | 17/155/8 |

### Table 1d. Same active rank 4: two groups of rank 2 against one group of rank 4, sparse

| Arm A | Arm B | Vanilla: A % | B % | A minus B, pp [95% CI] | W/T/L pairs | Anchored: A % | B % | A minus B, pp [95% CI] | W/T/L pairs |
|---|---|---|---|---|---|---|---|---|---|
| Sparse g = 2, top-2 (active rank 4) | Sparse g = 4, top-1 | 35.0 | 33.3 | +1.7 [-1.7, +5.0] | 9/165/6 | 40.0 | 35.0 | +5.0 [+1.1, +9.4]* | 19/151/10 |

### Table 2. Secondary metrics, shared LoRA

| Arm | Vanilla: forgetting (%) | immediate acquisition (%) | peak train GPU (GiB) | LR | seed gap (pp) | Anchored: forgetting (%) | immediate acquisition (%) | peak train GPU (GiB) | LR | seed gap (pp) |
|---|---|---|---|---|---|---|---|---|---|---|
| Additive r = 8 (base) | 70.1 | 90.6 | 6.0 | 5e-4 | 2.2 | 32.6 | 57.8 | 29.3 | 5e-4 | 6.7 |
| Sparse g = 1, top-1 | 69.4 | 85.6 | 6.0 | 5e-4 | 4.4 | 34.7 | 65.0 | 29.3 | 1e-3 | 14.4 |
| Sparse g = 2, top-1 | 66.7 | 88.3 | 6.0 | 5e-4 | 7.8 | 38.9 | 61.7 | 29.4 | 1e-3 | 8.9 |
| Sparse g = 4, top-1 | 63.2 | 83.9 | 6.0 | 5e-4 | 6.7 | 34.7 | 62.8 | 29.3 | 1e-3 | 3.3 |
| Sparse g = 2, top-2 (active rank 4) | 65.3 | 87.2 | 6.0 | 5e-4 | 5.6 | 40.3 | 70.6 | 29.3 | 1e-3 | 2.2 |
| Additive r = 1 | 63.9 | 78.9 | 5.9 | 1e-3 | 5.6 | 16.7 | 30.0 | 29.0 | 1e-3 | 5.6 |
| Additive r = 2 | 69.4 | 85.6 | 5.9 | 1e-3 | 6.7 | 26.4 | 42.8 | 29.1 | 1e-3 | 3.3 |
| Additive r = 4 | 86.1 | 96.7 | 5.9 | 1e-3 | 2.2 | 34.0 | 62.2 | 29.2 | 1e-3 | 7.8 |
| Multiplicative / Hadamard (Ryan Binder) | 53.5 | 83.3 | 6.4 | 5e-3 | 7.8 | 41.7 | 70.0 | 32.7 | 1e-2 | 11.1 |
| Polynomial (Uday Yadav) | - | - | - | 5e-4 | - | - | - | - | 5e-4 | - |

### Table 3. Final retention per dataset (mean of 2 seeds), shared LoRA

| Arm | Vanilla: Symbol-QA | Vanilla: LLM-QA | Vanilla: Real-QA | Anchored: Symbol-QA | Anchored: LLM-QA | Anchored: Real-QA |
|---|---|---|---|---|---|---|
| Additive r = 8 (base) | 20.0 | 20.0 | 63.3 | 21.7 | 30.0 | 45.0 |
| Sparse g = 1, top-1 | 20.0 | 23.3 | 46.7 | 20.0 | 40.0 | 51.7 |
| Sparse g = 2, top-1 | 20.0 | 21.7 | 63.3 | 13.3 | 31.7 | 48.3 |
| Sparse g = 4, top-1 | 20.0 | 21.7 | 58.3 | 16.7 | 35.0 | 53.3 |
| Sparse g = 2, top-2 (active rank 4) | 20.0 | 20.0 | 65.0 | 25.0 | 38.3 | 56.7 |
| Additive r = 1 | 20.0 | 21.7 | 43.3 | 0.0 | 28.3 | 23.3 |
| Additive r = 2 | 20.0 | 26.7 | 43.3 | 6.7 | 25.0 | 36.7 |
| Additive r = 4 | 20.0 | 25.0 | 38.3 | 23.3 | 36.7 | 45.0 |
| Multiplicative / Hadamard (Ryan Binder) | 20.0 | 30.0 | 71.7 | 26.7 | 38.3 | 48.3 |
| Polynomial (Uday Yadav) | - | - | - | - | - | - |

### Table 4. Final retention, merged LoRA per task

| Arm | Stored / active rank | Trainable params | LR (vanilla, merged / anchored, merged) | Vanilla, merged: final retention (%) | Delta vs base, pp [95% CI] | W/T/L pairs | Anchored, merged: final retention (%) | Delta vs base, pp [95% CI] | W/T/L pairs |
|---|---|---|---|---|---|---|---|---|---|
| **Base, merged LoRA per task (rate picked on dev tasks)** |  |  |  |  |  |  |  |  |  |
| Additive r = 8 (base) | 8 / 8 | 8.72M | 5e-4 / 1e-3 | 41.7 | reference | - | 52.2 | reference | - |
| **Sensitivity: the base at the rate that was not picked (not used for any comparison)** |  |  |  |  |  |  |  |  |  |
| Additive r = 8 (base) | 8 / 8 | 8.72M | 1e-3 / 5e-4 | 37.8 | -3.9 [-8.3, +0.6] | 5/163/12 | 34.4 | -17.8 [-25.0, -10.6]* | 13/122/45 |
| **Other operators (same protocol, filled when run)** |  |  |  |  |  |  |  |  |  |
| Multiplicative / Hadamard (Ryan Binder) | 8 / 8 | 8.72M | 2e-2 / 2e-2 | 46.1 | +4.4 [-1.1, +10.6] | 15/158/7 | 71.7 | +19.4 [+11.1, +27.8]* | 47/121/12 |
| Polynomial (Uday Yadav) | 8 / 8 | 8.72M | - | - | - | - | - | - | - |
| Orthogonal r = 8 (Manikrishneshwar Sasidhar) | 8 / 8 | 4.14M | - | - | - | - | - | - | - |
| Moment-gated (Joy Bhalla) | 8 / 8 | 8.72M | 5e-4 / 1e-3 | - | - | - | 44.4 | -7.8 [-14.4, -1.1]* | 15/136/29 |
| Additive r = 4 (parameter control for orthogonal) | 4 / 4 | 4.36M | - | - | - | - | - | - | - |

### Notes on how to read these tables

Tiny scale: 5 tasks x 6 items per dataset (30 items), Qwen3-1.7B-Base, 3 datasets x 2 seeds
(41, 42) = 6 runs per cell. One metric is about +-9 points at 50% accuracy, so read the intervals,
not the means. Final retention is the mean accuracy on all 5 tasks after the last task. Delta is
arm minus base, paired per item (same dataset, seed, item). Both seeds see the same 30 questions
per dataset, so the 180 item-by-seed pairs are 90 distinct questions; the 95% interval resamples
those questions (10,000 draws, both seeds of a question kept together), and `*` marks an interval
that excludes zero. W/T/L counts pairs where the arm is right and the base wrong, both or neither
right, and the arm wrong and the base right. Each arm runs at the learning rate picked on the dev
tasks (Tables 2 and 4 list it); rows with no pick yet are read at 5e-4. The merged base was picked on
12 dev runs: vanilla merged 5e-4 (0.444 vs 0.411), anchored merged 1e-3 (0.589 vs 0.567; the margin is
barely past the 0.02 tie width and Symbol-QA prefers 5e-4), and Table 4's sensitivity row shows what
the other rate would have given. Anchored runs are not
bit-reproducible (same-cluster reruns change about 3% of generated answers), so a gap of a few
pairs is within run-to-run noise. Vanilla retention is close to the floor (a vanilla model that
keeps only the last task scores 20%), which is why Symbol-QA vanilla is 20.0 for every arm.
Table 1b compares each sparse arm with dense additive of the same active rank, its own control (six
comparisons, no multiplicity correction); a large gap against a dense low-rank anchored arm mostly
reflects that arm failing to learn the new task (see immediate acquisition in Table 2), not better
retention. Table 1d compares two groups of rank 2 (top-2) with one group of rank 4, the same active rank
(Table 1c, the rate check, is mid only: tiny sparse arms ran at their picked rates). Results come from full A100s; slice runs
are excluded. Rows for the other
operators show `-` until their runs are in the same result trees; each is compared with additive
r = 8 in its own allocation (shared or merged, spec section 6.3).

## 5. Sparse decomposition at mid scale: full tables

186 runs from `runs/sparse/mid` and 18 multiplicative runs from `runs/hadamard/mid`, full A100 only. Generated by `python scripts/results_table.py runs/sparse/mid runs/hadamard/mid --scale mid`. Table 1c is the learning-rate check (each arm at both rates; the base compared at the same rate; under vanilla only the base ran at both). Table 1e compares the load-balanced router with the plain router at the same g, under both training methods. Table 1f reads the vanilla base and the balanced g = 1 arm at three rates. Tables 4 and 5 are the anchored merged setting: the additive base and moment-gated.

### Table 1. Final retention, shared LoRA: base vs sparse decomposition

| Arm | Stored / active rank | Trainable params | Vanilla: final retention (%) | Delta vs base, pp [95% CI] | W/T/L pairs | Anchored: final retention (%) | Delta vs base, pp [95% CI] | W/T/L pairs |
|---|---|---|---|---|---|---|---|---|
| **Base** |  |  |  |  |  |  |  |  |
| Additive r = 8 (base) | 8 / 8 | 8.72M | 36.7 | reference | - | 71.0 | reference | - |
| **Sparse decomposition (stored rank 8)** |  |  |  |  |  |  |  |  |
| Sparse g = 1, top-1 | 8 / 1 | 8.72M | 37.8 | +1.1 [-0.4, +2.6] | 116/2264/120 | 53.5 | -17.5 [-19.6, -15.4]* | 145/1773/582 |
| Sparse g = 2, top-1 | 8 / 2 | 8.72M | 36.7 | +0.0 [-1.5, +1.6] | 115/2247/138 | 59.0 | -12.0 [-14.1, -9.9]* | 189/1814/497 |
| Sparse g = 4, top-1 | 8 / 4 | 8.72M | 35.4 | -1.3 [-2.8, +0.3] | 111/2239/150 | 61.6 | -9.4 [-11.5, -7.4]* | 218/1818/464 |
| Sparse g = 2, top-2 (active rank 4) | 8 / 4 | 8.72M | 35.8 | -0.8 [-2.3, +0.6] | 104/2258/138 | 64.8 | -6.2 [-8.3, -4.2]* | 243/1880/377 |
| Sparse g = 1, top-1, balanced router | 8 / 1 | 8.72M | 40.2 | +3.5 [+2.0, +5.1]* | 164/2219/117 | 53.8 | -17.2 [-19.4, -15.0]* | 161/1750/589 |
| Sparse g = 2, top-1, balanced router | 8 / 2 | 8.72M | 36.6 | -0.0 [-1.6, +1.6] | 124/2233/143 | 53.3 | -17.7 [-19.9, -15.5]* | 161/1739/600 |
| Sparse g = 4, top-1, balanced router | 8 / 4 | 8.72M | 36.2 | -0.5 [-1.9, +1.0] | 108/2262/130 | 58.2 | -12.8 [-15.0, -10.6]* | 193/1812/495 |
| **Controls: dense additive at the same active rank** |  |  |  |  |  |  |  |  |
| Additive r = 1 | 1 / 1 | 1.09M | 32.0 | -4.7 [-6.3, -3.0]* | 74/2253/173 | 54.4 | -16.6 [-18.8, -14.6]* | 167/1738/595 |
| Additive r = 2 | 2 / 2 | 2.18M | 34.4 | -2.3 [-3.8, -0.8]* | 97/2245/158 | 58.7 | -12.3 [-14.3, -10.3]* | 185/1810/505 |
| Additive r = 4 | 4 / 4 | 4.36M | 33.1 | -3.6 [-5.0, -2.1]* | 84/2251/165 | 67.2 | -3.8 [-5.7, -1.9]* | 264/1892/344 |
| **Other operators (same protocol, filled when run)** |  |  |  |  |  |  |  |  |
| Multiplicative / Hadamard (Ryan Binder) | 8 / 8 | 8.72M | 53.4 | +16.7 [+14.7, +18.7]* | 413/2034/53 | 58.3 | -12.7 [-15.3, -10.1]* | 326/1483/691 |
| Polynomial (Uday Yadav) | 8 / 8 | 8.72M | - | - | - | - | - | - |

### Table 1b. Sparse decomposition vs dense additive at the same active rank

| Sparse arm (active rank g) | Dense control | Vanilla: sparse (LR 5e-4) % | dense (LR 1e-3) % | Delta, pp [95% CI] | W/T/L pairs | Anchored: sparse (LR 1e-3) % | dense (LR 1e-3) % | Delta, pp [95% CI] | W/T/L pairs |
|---|---|---|---|---|---|---|---|---|---|
| Sparse g = 1, top-1 | Additive r = 1 | 37.8 | 32.0 | +5.8 [+4.1, +7.4]* | 157/2281/62 | 53.5 | 54.4 | -0.9 [-2.9, +1.2] | 304/1883/313 |
| Sparse g = 2, top-1 | Additive r = 2 | 36.7 | 34.4 | +2.3 [+0.9, +3.8]* | 121/2296/83 | 59.0 | 58.7 | +0.3 [-1.8, +2.3] | 354/1804/342 |
| Sparse g = 4, top-1 | Additive r = 4 | 35.4 | 33.1 | +2.3 [+0.8, +3.7]* | 126/2290/84 | 61.6 | 67.2 | -5.7 [-7.6, -3.8]* | 234/1866/400 |
| Sparse g = 2, top-2 (active rank 4) | Additive r = 4 | 35.8 | 33.1 | +2.7 [+1.2, +4.3]* | 138/2271/91 | 64.8 | 67.2 | -2.5 [-4.5, -0.4]* | 301/1844/355 |
| Sparse g = 1, top-1, balanced router | Additive r = 1 | 40.2 | 32.0 | +8.2 [+6.5, +9.9]* | 212/2222/66 | 53.8 | 54.4 | -0.6 [-2.9, +1.7] | 368/1764/368 |
| Sparse g = 2, top-1, balanced router | Additive r = 2 | 36.6 | 34.4 | +2.3 [+0.7, +3.8]* | 128/2286/86 | 53.3 | 58.7 | -5.5 [-7.6, -3.3]* | 278/1825/397 |
| Sparse g = 4, top-1, balanced router | Additive r = 4 | 36.2 | 33.1 | +3.1 [+1.5, +4.7]* | 146/2267/87 | 58.2 | 67.2 | -9.0 [-11.2, -6.8]* | 242/1794/464 |

### Table 1c. Learning-rate check: each arm at both rates, base compared at the same rate (anchored for every arm; vanilla only the base ran at both)

| Arm | Vanilla 5e-4 % | Vanilla 1e-3 % | Delta vs base at 5e-4, pp [95% CI] | Delta vs base at 1e-3, pp [95% CI] | Rate effect, 1e-3 minus 5e-4, pp [95% CI] | Anchored 5e-4 % | Anchored 1e-3 % | Delta vs base at 5e-4, pp [95% CI] | Delta vs base at 1e-3, pp [95% CI] | Rate effect, 1e-3 minus 5e-4, pp [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|
| Additive r = 8 (base) | 36.7 | 31.4 | reference | reference | -5.2 [-6.7, -3.8]* | 71.0 | 75.1 | reference | reference | +4.1 [+2.2, +6.0]* |
| Sparse g = 1, top-1 | 37.8 | - | +1.1 [-0.4, +2.6] | - | - | 55.3 | 53.5 | -15.7 [-17.7, -13.7]* | -21.6 [-23.8, -19.5]* | -1.8 [-3.9, +0.3] |
| Sparse g = 2, top-1 | 36.7 | - | +0.0 [-1.5, +1.6] | - | - | 57.5 | 59.0 | -13.5 [-15.5, -11.4]* | -16.1 [-18.3, -14.1]* | +1.5 [-0.6, +3.5] |
| Sparse g = 4, top-1 | 35.4 | - | -1.3 [-2.8, +0.3] | - | - | 58.9 | 61.6 | -12.1 [-14.1, -10.1]* | -13.6 [-15.6, -11.5]* | +2.6 [+0.6, +4.7]* |

### Table 1d. Same active rank 4: two groups of rank 2 against one group of rank 4, sparse

| Arm A | Arm B | Vanilla: A % | B % | A minus B, pp [95% CI] | W/T/L pairs | Anchored: A % | B % | A minus B, pp [95% CI] | W/T/L pairs |
|---|---|---|---|---|---|---|---|---|---|
| Sparse g = 2, top-2 (active rank 4) | Sparse g = 4, top-1 | 35.8 | 35.4 | +0.5 [-1.1, +2.0] | 118/2269/113 | 64.8 | 61.6 | +3.2 [+1.2, +5.3]* | 372/1868/260 |

### Table 1e. Load-balanced router against the plain router at the same g

| Arm A | Arm B | Vanilla: A % | B % | A minus B, pp [95% CI] | W/T/L pairs | Anchored: A % | B % | A minus B, pp [95% CI] | W/T/L pairs |
|---|---|---|---|---|---|---|---|---|---|
| Sparse g = 1, top-1, balanced router | Sparse g = 1, top-1 | 40.2 | 37.8 | +2.4 [+0.9, +4.1]* | 145/2261/94 | 53.8 | 53.5 | +0.3 [-1.8, +2.4] | 322/1865/313 |
| Sparse g = 2, top-1, balanced router | Sparse g = 2, top-1 | 36.6 | 36.7 | -0.1 [-1.6, +1.5] | 119/2266/115 | 53.3 | 59.0 | -5.7 [-7.9, -3.6]* | 242/1885/373 |
| Sparse g = 4, top-1, balanced router | Sparse g = 4, top-1 | 36.2 | 35.4 | +0.8 [-0.7, +2.4] | 118/2281/101 | 58.2 | 61.6 | -3.3 [-5.3, -1.4]* | 281/1882/337 |

### Table 1f. Vanilla learning rate at three rates: the base and the balanced g = 1 arm (the two arms run below 5e-4), each against the base at the same rate

| Arm | 2.5e-4 % | 5e-4 % | 1e-3 % | Delta vs base at 2.5e-4, pp [95% CI] | Delta vs base at 5e-4, pp [95% CI] | Delta vs base at 1e-3, pp [95% CI] | Rate effect, 5e-4 minus 2.5e-4, pp [95% CI] | Rate effect, 1e-3 minus 5e-4, pp [95% CI] |
|---|---|---|---|---|---|---|---|---|
| Additive r = 8 (base) | 36.8 | 36.7 | 31.4 | reference | reference | reference | -0.1 [-1.7, +1.5] | -5.2 [-6.7, -3.8]* |
| Sparse g = 1, top-1, balanced router | 39.8 | 40.2 | - | +3.0 [+1.3, +4.8]* | +3.5 [+2.0, +5.1]* | - | +0.4 [-1.1, +2.0] | - |

### Table 2. Secondary metrics, shared LoRA

| Arm | Vanilla: forgetting (%) | immediate acquisition (%) | peak train GPU (GiB) | LR | seed gap (pp) | Anchored: forgetting (%) | immediate acquisition (%) | peak train GPU (GiB) | LR | seed gap (pp) |
|---|---|---|---|---|---|---|---|---|---|---|
| Additive r = 8 (base) | 70.3 | 92.9 | 7.2 | 5e-4 | 2.7 | 26.6 | 92.3 | 30.3 | 5e-4 | 2.1 |
| Sparse g = 1, top-1 | 64.2 | 89.1 | 7.3 | 5e-4 | 2.5 | 48.4 | 92.2 | 29.1 | 1e-3 | 2.2 |
| Sparse g = 2, top-1 | 67.6 | 90.8 | 7.3 | 5e-4 | 0.7 | 42.4 | 92.9 | 30.3 | 1e-3 | 1.3 |
| Sparse g = 4, top-1 | 72.8 | 93.6 | 7.3 | 5e-4 | 2.2 | 37.6 | 91.6 | 30.3 | 1e-3 | 5.4 |
| Sparse g = 2, top-2 (active rank 4) | 70.2 | 92.0 | 7.3 | 5e-4 | 3.4 | 37.2 | 94.5 | 30.3 | 1e-3 | 2.6 |
| Sparse g = 1, top-1, balanced router | 61.2 | 89.2 | 7.3 | 5e-4 | 1.6 | 48.2 | 92.4 | 29.0 | 1e-3 | 3.7 |
| Sparse g = 2, top-1, balanced router | 67.8 | 90.9 | 7.3 | 5e-4 | 1.7 | 44.5 | 88.9 | 30.0 | 1e-3 | 6.1 |
| Sparse g = 4, top-1, balanced router | 71.0 | 93.0 | 7.3 | 5e-4 | 2.8 | 42.7 | 92.4 | 30.3 | 1e-3 | 5.8 |
| Additive r = 1 | 74.7 | 91.8 | 7.1 | 1e-3 | 2.1 | 34.5 | 81.8 | 30.0 | 1e-3 | 5.7 |
| Additive r = 2 | 71.7 | 91.7 | 7.2 | 1e-3 | 0.7 | 38.9 | 89.8 | 30.1 | 1e-3 | 4.9 |
| Additive r = 4 | 74.7 | 92.8 | 7.2 | 1e-3 | 1.7 | 31.3 | 92.2 | 30.2 | 1e-3 | 3.4 |
| Multiplicative / Hadamard (Ryan Binder) | 51.0 | 94.2 | 7.9 | 5e-3 | 3.5 | 19.0 | 72.7 | 33.5 | 1e-2 | 3.6 |
| Polynomial (Uday Yadav) | - | - | - | 5e-4 | - | - | - | - | 5e-4 | - |

### Table 3. Final retention per dataset (mean of 2 seeds), shared LoRA

| Arm | Vanilla: Symbol-QA | Vanilla: LLM-QA | Vanilla: Real-QA | Anchored: Symbol-QA | Anchored: LLM-QA | Anchored: Real-QA |
|---|---|---|---|---|---|---|
| Additive r = 8 (base) | 22.6 | 30.0 | 57.4 | 69.8 | 73.0 | 70.2 |
| Sparse g = 1, top-1 | 20.2 | 28.3 | 64.8 | 46.7 | 61.2 | 52.6 |
| Sparse g = 2, top-1 | 19.9 | 28.0 | 62.2 | 49.4 | 67.8 | 59.8 |
| Sparse g = 4, top-1 | 20.7 | 28.0 | 57.4 | 56.6 | 65.3 | 62.8 |
| Sparse g = 2, top-2 (active rank 4) | 20.4 | 27.9 | 59.2 | 64.3 | 70.4 | 59.6 |
| Sparse g = 1, top-1, balanced router | 20.2 | 31.2 | 69.2 | 46.8 | 62.0 | 52.6 |
| Sparse g = 2, top-1, balanced router | 20.9 | 28.0 | 61.0 | 43.6 | 64.6 | 51.6 |
| Sparse g = 4, top-1, balanced router | 20.5 | 29.1 | 59.0 | 56.1 | 64.6 | 54.0 |
| Additive r = 1 | 20.1 | 26.7 | 49.2 | 42.6 | 64.5 | 56.0 |
| Additive r = 2 | 20.4 | 26.9 | 55.8 | 52.2 | 63.4 | 60.6 |
| Additive r = 4 | 21.4 | 25.7 | 52.2 | 66.4 | 71.7 | 63.6 |
| Multiplicative / Hadamard (Ryan Binder) | 31.6 | 42.9 | 85.6 | 54.0 | 53.8 | 67.2 |
| Polynomial (Uday Yadav) | - | - | - | - | - | - |

### Table 4. Final retention, merged LoRA per task, anchored (the merged base and moment-gated)

| Arm | Stored / active rank | Trainable params | LR (anchored, merged) | Anchored, merged: final retention (%) | Delta vs base, pp [95% CI] | W/T/L pairs |
|---|---|---|---|---|---|---|
| **Base, merged LoRA per task (rate picked on dev tasks)** |  |  |  |  |  |  |
| Additive r = 8 (base) | 8 / 8 | 8.72M | 1e-3 | 91.8 | reference | - |
| **Other operators (same protocol, filled when run)** |  |  |  |  |  |  |
| Multiplicative / Hadamard (Ryan Binder) | 8 / 8 | 8.72M | - | - | - | - |
| Polynomial (Uday Yadav) | 8 / 8 | 8.72M | - | - | - | - |
| Orthogonal r = 8 (Manikrishneshwar Sasidhar) | 8 / 8 | 4.14M | - | - | - | - |
| Moment-gated (Joy Bhalla) | 8 / 8 | 8.72M | 1e-3 | 91.1 | -0.6 [-2.1, +0.8] | 154/2190/156 |
| Additive r = 4 (parameter control for orthogonal) | 4 / 4 | 4.36M | - | - | - | - |

### Table 5. Final retention per dataset (mean of 2 seeds), merged LoRA, anchored

| Arm | Anchored, merged: Symbol-QA | Anchored, merged: LLM-QA | Anchored, merged: Real-QA |
|---|---|---|---|
| Additive r = 8 (base) | 89.5 | 93.0 | 92.8 |
| Multiplicative / Hadamard (Ryan Binder) | - | - | - |
| Polynomial (Uday Yadav) | - | - | - |
| Orthogonal r = 8 (Manikrishneshwar Sasidhar) | - | - | - |
| Moment-gated (Joy Bhalla) | 91.7 | 92.3 | 89.4 |
| Additive r = 4 (parameter control for orthogonal) | - | - | - |

### Notes on how to read these tables

Mid scale: 5 tasks, every item of each task (100, 100 and 50 test items per task for Symbol-QA,
LLM-QA and Real-QA, so 500 + 500 + 250 = 1,250 questions per seed), Qwen3-1.7B-Base, 3 datasets x
2 seeds (41, 42) = 6 runs per cell. Final retention is the mean accuracy on all 5 tasks after the
last task. Delta is arm minus base, paired per item (same dataset, seed, item). Both seeds see the
same questions, so the 2,500 item-by-seed pairs are 1,250 distinct questions; the 95% interval
resamples those questions (10,000 draws, both seeds of a question kept together), and `*` marks an
interval that excludes zero. That interval measures test-set noise only. With 2 seeds, the
run-to-run variation of training is not in it, so it understates the total uncertainty; the seed gap
column in Table 2 shows how far two seeds of the same arm differ, and a difference smaller than
that is not evidence of an effect. W/T/L counts pairs where the arm is right and the base wrong,
both or neither right, and the arm wrong and the base right. Each arm runs at the learning rate
picked on the tiny dev tasks (Table 2 lists it); that pick was made at 10 optimizer steps per task
and mid scale has about 130, so it may not be the best rate here. Table 1c checks that for the
anchored arms: it reads the base and each sparse arm at both rates, compares each sparse arm with
the base at the same rate, and shows the effect of the rate on each arm. Under vanilla training only
the base was run at both rates (the sparse arms and the balanced router stay at their 5e-4), so the
vanilla columns show the base's rate effect and `-` elsewhere. Table 1f adds 2.5e-4 for the two vanilla
arms that were run there, the base and the balanced g = 1 arm, each against the base at the same rate. It is a sensitivity check,
not a re-pick: the rates in Tables 1 to 3 stay the ones chosen on the dev tasks, because choosing
them again from these test results would tune on the test set. Anchored runs are not
bit-reproducible (same-cluster reruns change about 3% of generated answers). Table 1b compares each
sparse arm with dense additive of the same active rank, its own control (seven comparisons, no
multiplicity correction). The arm "g = 2, top-2" activates two groups of rank 2 per token (active
rank 4); it ran under both training methods, each at its sparse rate (5e-4 vanilla, 1e-3 anchored), and
Table 1d sets it against sparse g = 4 (one group of rank 4, the same active rank). Table 1e sets each
balanced-router arm against the plain router at the same g, under both methods. A large gap against a dense low-rank anchored arm can reflect that arm
failing to learn the new task (see immediate acquisition in Table 2), not better retention.
Results come from full A100s; slice runs are excluded. Tables 4 and 5 hold the anchored merged setting
only: the merged base and moment-gated, both on full A100s at 1e-3 (each at the rate picked on dev tasks;
moment-gated's pick used 6 anchored-merged dev runs). Vanilla merged runs at mid scale exist only on a slice and are
not in them. Rows for the other operators show `-` until their runs are in the same result trees.

## 6. Not run, and what would change the picture

| Open item | Why it matters | Cost |
|---|---|---|
| Polynomial (Uday Yadav) | One of the five operators has no numbers; its rows in tiny Tables 1 to 4 are filled when its runs land in the same result trees | Its runs |
| Multiplicative: anchored rate at mid scale, and merged at mid scale | Anchored multiplicative moves 15 points between 1e-2 and 5e-3 at mid scale; a mid-scale dev sweep (or a third rate) would settle which rate it should be reported at. Merged multiplicative has tiny-scale runs only | About 3 A100-hours per mid batch of 6 anchored runs |
| Multiplicative at ranks 2 and 4 (`--tier had_ranks`) against additive r = 2 and 4 | Separates the multiplicative structure from its higher realized rank (H1), which rank 8 alone cannot | About 6 A100-hours at tiny scale |
| Team agreement on the acquisition gate | Multiplicative's rates depend on it; the same gate would ask the anchored sparse arm and the dense controls to try 2e-3, where the top rate won by more than the tie width | None |
| Orthogonal at mid scale | Tiny scale cannot judge an operator that needs 3e-3 and a learning-rate pick made at 10 steps per task | Mani's grid at mid |
| The `--moment-normalize` ablation | Tests the explanation that moment-gated is additive scaled by one number (gates rescaled to average 1); the one cell with a gap is Real-QA under vanilla | Joy's runs, or about 12 mid runs on a full A100 |
| Moment-gated, vanilla, on a full A100 (with its additive control) | Joy's vanilla merged mid numbers are from a slice and have no paired intervals, so they are not in the generated tables | 12 vanilla merged mid runs, a small fraction of an A100-hour each |
| Balanced router with the bias frozen after task 0 | Tests the routing-drift explanation for why balancing did not help (spec section 7.1) | About 1.5 A100-hours at mid scale for g = 1 and 2 |
| Anchored base at 2e-3 at mid scale | The base gained 4.1 points from 5e-4 to 1e-3 and was at the edge of the grid; a higher rate may raise it further | About 1.5 A100-hours |
| A learned router for sparse groups (a softmax over groups on the low-rank activation, trained by backpropagation through the group weights) | The current router has no trained parameters; tasks share groups (cosine 0.80 to 0.99), so a router that learns task-specific groups is the one thing that could cut interference. Design and risks in spec section 5.4; expected to show, if at all, under vanilla training | An operator variant, bridge changes and tests, then about 6 vanilla mid runs and dev-task rate picks |

## 7. Sources and how to reproduce

- **Sathvik Napa's rows** (sparse, additive controls, merged base): the per-run results and metadata in [runs/sparse/](../runs/sparse/README.md) (`tiny/` and `mid/`), read by `scripts/results_table.py`. Tests: `tests/test_results_table.py`. Routing audit of every sparse run: [route_audit.md](route_audit.md) and [route_audit_runs.csv](route_audit_runs.csv), built by `scripts/route_audit.py`.
- **Multiplicative rows** (Ryan Binder): the per-run results in [runs/hadamard/](../runs/hadamard/README.md) (`tiny/`, `mid/`, the phase-0 `smoke/` pairs and the `parity/` cells), read by `scripts/results_table.py` together with `runs/sparse`; rates in `PICKED_LR` (`scripts/grid_coverage.py`). Runbook and decision log: [HADAMARD_PIPELINE.md](HADAMARD_PIPELINE.md). Realized rank: `realized_rank.json` in each measured run folder.
- **Orthogonal rows** (Manikrishneshwar Sasidhar): branch `ortho`, files `ortho/RESULTS.md`, `ortho/compare.txt` and `ortho/lr.txt`. Copied as written; not recomputed.
- **Moment-gated rows, vanilla** (Joy Bhalla): branch `moment-merge-results`, spec section 12.1. Copied as written, except the tiny mean (equal-weighted over her three per-dataset values) and the mid mean.
- **Moment-gated rows, anchored**: the per-run results and gate logs (`gate_stats.jsonl`) in `runs/sparse/{tiny,mid}/*/si_sd_replay_merge/{additive,moment}/`, read by `scripts/results_table.py`; `python scripts/gate_report.py <run directory>` summarises a gate log.
- **Giving teammates' rows real intervals.** `results_table.py` computes paired per-question intervals when it can read `manifest.json` and `results.json` for both arms. If Joy and Mani push those files, or run the script on their trees, their rows get the same intervals as the sparse rows and the "not reported" cells go away.
- **Rebuild the tables:** `python scripts/results_table.py runs/sparse/tiny runs/hadamard/tiny --scale tiny --out results/main_table` and `python scripts/results_table.py runs/sparse/mid runs/hadamard/mid --scale mid --out results/main_table_mid` (writes `.md` and `.tex`); `python scripts/route_audit.py runs/sparse/tiny runs/sparse/mid --out docs/route_audit` rebuilds the routing audit.
