# What the orthogonal arm does, and why (plain-language explainer)

Written Dec 5, 2026, while the last control runs were finishing. The "expected" numbers in
Part 5 are predictions from the learning-rate sweep and the first main runs; replace them with
the final `python -m ortho.report compare runs` output.

---

## Part 1: What the project studies

### The problem: catastrophic forgetting
If you fine-tune a language model on task A and then on task B, it usually gets much worse at
A, because training on B moves the same weights that stored A. That is **catastrophic
forgetting**. **Continual learning** studies how to learn a sequence of tasks without losing
the earlier ones.

### The benchmark: ComposeCL
- **Tasks** are lists of question-answer pairs to memorize. Symbol-QA is random key-value pairs
  (like a made-up phone book); LLM-QA and Real-QA use more natural questions.
- **The test:** after learning tasks 2-5, can the model still answer task 1's questions?
- In the ComposeCL paper, plain sequential fine-tuning keeps only **1.2%** of earlier tasks
  after 100 tasks; their best method raises that to **34.9%**.

### LoRA and "merged allocation"
Fine-tuning all 1.7 billion weights is expensive. **LoRA** trains two small matrices per layer,
B and A, and adds their product to the frozen weight: `W -> W + B A` (about 0.5% of the
parameters).

**Merged allocation**, for each task:
1. Train a fresh LoRA adapter on the task.
2. Fold it permanently into the weights.
3. Start the next task with a new, empty adapter.

### The three scores
- **Immediate accuracy (acquisition):** how well each task is answered right after training on it.
- **Final accuracy (retention):** how much of all 5 tasks survives at the end of the stream.
- **Forgetting:** the drop between the two.

---

## Part 2: "Plain" and "anchored"

The two ways the task stream is trained. They differ in whether anything actively fights
forgetting.

### Plain (`merge`)
Train on the current task with the normal loss, merge, move on. **Nothing protects old tasks.**
In our runs, final accuracy is often exactly **0.200**: with 5 tasks, that means the model
remembers the last task and essentially nothing before it.

### Anchored (`si_sd_replay_merge`)
"Anchors" are extra losses during training that pull the model back toward what it knew.
ComposeCL combines three:

| Anchor | What it does | Analogy |
|---|---|---|
| **SI (Synaptic Intelligence)** | Tracks which weights mattered most for earlier tasks and penalizes changing them. | "Don't touch the load-bearing walls." |
| **Self-distillation** | Saves a frozen copy of the model (the "teacher") before each task and penalizes the model's outputs for drifting from the teacher's. | "Keep answering the way you used to." |
| **Generative replay** | The teacher generates 300 text samples of its own; the model trains on them alongside the new task, so old knowledge is rehearsed without storing old data. | "Practise from your own memory." |

Replay generation is why anchored runs take about 18 minutes and plain ones about 2.

### Why both settings
- **Plain:** does the operator by itself reduce forgetting?
- **Anchored:** does it still help on top of the best existing method, or do the anchors
  already do whatever it would do?

---

## Part 3: The operator, and why it might help

The proposal's hypothesis for this arm is **H2: geometry-preserving updates reduce
interference and forgetting.**

- **Additive LoRA:** `W -> W + B A`. Adds a new component to the weights; can push stored
  knowledge in arbitrary directions and change the size of weight vectors.
- **Orthogonal (this arm):** `W -> W Q`, with `Q = (I - S)(I + S)^-1` and `S = A^T (P - P^T) A`
  (P is a small 8x8 matrix). Q is a **rotation**, which:
  - keeps every row of W the same length;
  - keeps the angles between input directions;
  - only re-mixes how input directions map onto the weight rows.

**Intuition:** if knowledge is stored in the weights' geometry, a rotation reshuffles less
violently than an addition, so new tasks should interfere less. The idea comes from
Orthogonal Fine-Tuning (OFT) in image generation.

**The catch:** a rotation is a constrained update. It cannot make weights bigger or add new
components, so it may also learn new tasks less well.

---

## Part 4: Why all the extra pieces

Each one exists so the final comparison measures the operator, not something else.

1. **Learning-rate sweep.** At the team's rate (5e-4) orthogonal learned **0%**: the weights
   moved 0.1%. Per step, a rotation changes W about 12x less than an addition at the same rate
   (`python -m ortho.lr_scale`). Comparing at one shared rate would only show "it trains
   slowly", a tuning artifact. So each operator gets its own best rate, as the proposal also
   asks (it cites "LoRA Without Regret").
2. **Dev tasks 50-54 for the sweep.** The rate is chosen on different tasks than the reported
   ones (0-4), so the choice is not tuned on the test.
3. **Two controls.**
   - **Additive r = 8:** standard LoRA at the same rank, the baseline.
   - **Additive r = 4:** orthogonal r = 8 trains about 4.1 M parameters (B is unused);
     additive r = 8 trains 8.7 M, additive r = 4 about 4.4 M. The r = 4 control removes the
     excuse "orthogonal just had half the parameters".
4. **2 seeds x 3 datasets.** With 30 test items per dataset, one run can swing about 9 points
   by chance. Paired comparisons (same dataset and seed, only the operator differs) separate
   real differences from noise.
5. **Geometry logging** (`orth_stats.jsonl`, `python -m ortho.report geometry runs`). H2 is a
   claim about mechanism. Logged per task and layer:
   - rotation size `|Q - I|`;
   - orthogonality error (about 1e-7: Q really is a rotation);
   - `|dW| / |W|`, how much the weights actually changed;
   - row-norm drift.
6. **Queue, resume, weight deletion.** Skipjack allows one job per user, 4 h per job, and a
   saved model is 3.4 GB. The queue runs many experiments per job, resumes from the last
   finished task, and deletes weights once a run is scored.

### What was run

| Step | Runs | Result |
|---|---|---|
| Smoke test | 2 | runs, fits on the GPU, teacher path works |
| Orthogonal learning-rate sweep (dev tasks) | 24 | best rate **3e-3** for both settings |
| Additive learning-rate sweep (dev tasks) | 24 | 5e-4 for merge, 1e-3 for anchored |
| Main orthogonal runs (tasks 0-4) | 12 | done |
| Additive controls r = 4 and r = 8 (tasks 0-4) | 24 | running at time of writing |

### Learning-rate sweep results (dev tasks, seed 41, mean of 3 datasets)

| Arm | Method | Best rate | Final | Immediate |
|---|---|---|---|---|
| orth_r8 | merge | 3e-3 | 0.211 | 0.756 |
| orth_r8 | anchored | 3e-3 | 0.378 | 0.533 |
| add_r8 | merge | 5e-4 | 0.433 | 0.911 |
| add_r8 | anchored | 1e-3 | 0.589 | 0.756 |
| add_r4 | merge | 5e-4 (tie) | 0.367 | 0.767 |
| add_r4 | anchored | 1e-3 | 0.411 | 0.544 |

Orthogonal at 5e-4 scored 0.000 in both settings; at 1e-2 it was worse than at 3e-3 in both
(the weights move about 8% per task and training becomes unstable).

---

## Part 5: What to expect (predictions, to be checked)

### Plain `merge`

| | Orthogonal (measured) | Additive r = 8 (expected) | Additive r = 4 (expected) |
|---|---|---|---|
| Final | 0.25 | about 0.2-0.3 | about 0.2-0.3 |
| Immediate | 0.84 | about 0.9 | about 0.75-0.85 |
| Forgetting | 0.74 | about 0.6-0.7 | about 0.5-0.65 |

Expected: no meaningful difference in final accuracy. Without anchors every operator forgets
almost everything but the last task. **H2 not supported in the plain setting.** Orthogonal
learns each task nearly as well as additive at its tuned rate, which is itself worth reporting.

### Anchored

| | Orthogonal (measured) | Additive r = 8 (expected) | Additive r = 4 (expected) |
|---|---|---|---|
| Final | 0.32 | about 0.45-0.6 | about 0.35-0.45 |
| Immediate | 0.44 | about 0.7-0.75 | about 0.5-0.55 |
| Forgetting | 0.15 | about 0.15-0.25 | about 0.1-0.2 |

Expected:
- Orthogonal loses to additive r = 8 on final accuracy, likely by 0.15-0.25.
- Against r = 4 (equal parameters) it is closer: a narrow loss or within noise.
- Orthogonal likely shows the lowest forgetting, **which is probably not a win for H2.**

**The trap to avoid:** you cannot forget what you never learned. Anchored orthogonal's
immediate accuracy is only 0.44, so it has less to lose. A fairer measure is the fraction of
learned knowledge that survives, final / immediate:
- orthogonal: 0.32 / 0.44 = about 73%;
- additive r = 8 (dev tasks): 0.59 / 0.76 = about 78%.

About the same. The honest reading: the rotation trades learning for apparent stability
without retaining a larger share of what it learns.

### Overall expected verdict
**H2 not supported at this scale.** The orthogonal update does not reduce forgetting relative
to additive LoRA once you account for how much it learns; it needs a 6x higher learning rate
to learn at all, and lands between additive r = 4 and r = 8. The proposal states that negative
results are informative, and this one is well controlled: tuned rates, a parameter-matched
control, verified orthogonality, measured geometry.

### Caveats for the report
1. **Tiny scale:** 6 items per task, 10 optimizer steps per task, 5 tasks, a 1.7B model (the
   paper used 4B and 100 tasks).
2. **Different learning rates:** orthogonal 3e-3, additive 5e-4 / 1e-3. Required for
   fairness; state why.
3. **Edge of the additive grid:** the additive best rates sit at the end of a two-rate grid, so
   the additive baselines may be slightly better than measured. This only strengthens a
   negative conclusion.
4. **Noise:** 30 items per dataset, 2 seeds; differences under about 0.1 are within noise.
   Report wins / ties / losses next to means.

### What could still surprise us
- **Anchored orthogonal close to r = 8, or clearly above r = 4, on final accuracy:** partial
  support for H2, i.e. the rotation works well *with* anchors.
- **Geometry:** in anchored runs the rotation is largest on task 0 (about 0.55) and smaller
  afterwards (about 0.17). The anchors visibly restrain the rotation, a mechanistic finding
  worth reporting either way.
