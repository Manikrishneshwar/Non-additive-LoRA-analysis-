# Orthogonal LoRA arm (self-contained)

Everything for the orthogonal operator lives in this folder. Shared files (`adapter_ops/`,
`scripts/`, `hooks/`, `slurm/`, `tests/`) are only **imported, never edited**, so this folder
merges without conflicts with the other operators' branches.

**Operator** (proposal, Methods table): `W' = W₀ Q`, `Q = (I − S)(I + S)⁻¹`, `S = Aᵀ(P − Pᵀ)A`,
merged allocation only. Trainable: `A` (r × n) and the r × r skew generator `P`; `B` is unused
and frozen. `P = 0` at the start of every task, so each task starts from the merged model.
**Primary comparison:** merged additive r = 8. **Parameter-matched control:** merged additive
r = 4 (Qwen3-1.7B: orthogonal r = 8 trains 4.14 M parameters, additive r = 4 4.36 M, r = 8 8.72 M).

## What is in here

| File | Purpose |
|---|---|
| `bridge.py` | PEFT 0.19.1 bridge for the orthogonal operator (see below for what it fixes) |
| `geometry.py` | per-merge geometry: rotation size, orthogonality error, row-norm drift |
| `hooks/sitecustomize.py` | installs the bridge in upstream's training process (`ORTHO_BRIDGE=1`) |
| `run.py` | one run (train + evaluate) via upstream's unmodified `train.py` / `evaluate.py` |
| `grid.py` | tiers of runs, executed as a resumable queue inside one Slurm job |
| `report.py` | learning-rate pick, comparison with the controls, geometry summary |
| `lr_scale.py` | the measurement behind the learning-rate grid (CPU, ~1 min) |
| `skipjack/setup.sh` | one-time setup on the Skipjack login node |
| `skipjack/ortho_queue.sbatch` | the Skipjack job (one 2g.20gb slice, 4 h) |
| `tests/` | 22 CPU tests (bridge on a toy PEFT model following upstream's adapter lifecycle; planner; report) |

### What the bridge fixes relative to the shared `adapter_ops/peft_bridge.py`

1. **Anchored runs crashed at task 2.** Upstream's self-distillation and replay teachers are
   added with `model.add_adapter(...)`, which bypasses `get_peft_model`, so they never got a
   skew parameter and the teacher forward raised `AttributeError`. Here `P` lives in a
   `lora_skew` ModuleDict registered as a PEFT adapter layer, so PEFT creates, upcasts,
   freezes, switches and deletes it for every adapter, and upstream's name-based teacher
   copy (`.default.` → `._sd_teacher.`) and freeze find it.
2. **`B` was silently trainable again** after every `set_adapter("default")` (it got no gradient
   but entered SI, resume state and the parameter count). It now stays frozen.
3. **Teacher forwards and replay generation** reuse `D` and `W Aᵀ` instead of recasting every
   weight to fp32 at each decoding step (cache keyed on the tensors' version counters).
4. **Diagnostics for H2:** every merge appends one line per task to `orth_stats.jsonl` in the
   run directory.

Verified on CPU: the 22 tests, and a full 2-task anchored run (`si_sd_replay_merge`: teacher
snapshot, replay generation, distillation, SI, merge, evaluation) and a plain `merge` run
through upstream's real `train.py` / `evaluate.py` on a tiny random Qwen3 with the real
tokenizer. **Not yet verified: anything on a GPU, memory on a 20 GB slice, real timings.**

### Learning-rate grid: 1e-3, 3e-3, 1e-2 (differs from the spec's 5e-4 / 1e-3)

Under AdamW the orthogonal update `W(Q − I)` is much smaller per step than additive LoRA's
`ρBA` at the same learning rate. `python -m ortho.lr_scale` (one 1024 × 1024 layer, PEFT's
initialisation, 10 steps, as many as a 6-item task gets):

| lr | additive ‖ΔW‖/‖W‖ | orthogonal ‖ΔW‖/‖W‖ | ratio |
|---|---|---|---|
| 5e-4 | 2.6e-2 | 1.8e-3 | 15× |
| 1e-3 | 5.4e-2 | 4.5e-3 | 12× |
| 3e-3 | 1.4e-1 | 3.5e-2 | 4× |
| 1e-2 | 1.7e-1 | 9.4e-2 | 1.8× |

At the team's rates orthogonal barely moves the weights in a 10-step task, so the comparison
would be "a smaller learning rate", not "a different operator". The grid keeps 1e-3 (shared
with the team) and adds 3e-3 and 1e-2. **State this in the report.** The additive controls
use the team's 5e-4 / 1e-3.

## Running on Skipjack: exact steps

Facts this relies on (course page plus the team's measurements in Dec 2026):

* Login with `ssh <JHED>@login.arch.jhu.edu` (browser MFA). Do setup on the login node; never train there.
* Partition `interactive_gpu`, one A100 MIG `2g.20gb` slice (~20 GB) per job, 4 h cap.
* **One job per user, queued or running.** That is why one job runs a whole tier as a queue.
* Anchored runs need micro-batch 4 (batch 8 ran out of memory at 19.5 GB). The planner does
  this automatically; plain `merge` runs keep batch 8.
* Measured at tiny scale: a 5-task `merge` run takes ~1.5 min of training, an anchored run
  ~5.5 min per task after the first (replay generation). Orthogonal training may be slower
  (unmeasured until the smoke job).

### 0. Get the code onto Skipjack (once)

**Option A (git).** On your laptop, from the repo root, commit and push the `ortho` branch:

```bash
git add ortho
git commit -m "Orthogonal operator: self-contained bridge, runner, queue, report"
git push -u origin ortho
```

Then on the Skipjack login node:

```bash
git clone https://github.com/Manikrishneshwar/Non-additive-LoRA-analysis-.git nlp
cd nlp && git checkout ortho
```

If the repository is private, `git clone` asks for a GitHub username and a personal access token.

**Option B (copy).** From PowerShell on your laptop (copies the repo, a few MB; nothing else is needed):

```powershell
scp -r "C:\Users\manik\OneDrive\Desktop\JHU\SEM 3\nlp" <JHED>@login.arch.jhu.edu:~/nlp
```

### 1. One-time setup (login node, ~15-30 min)

```bash
cd ~/nlp
bash ortho/skipjack/setup.sh
```

This clones upstream ComposeCL at the pinned commit into `third_party/`, makes a venv at
`~/venvs/composecl` with upstream's pinned packages (peft 0.19.1), downloads Qwen3-1.7B-Base
(~3.5 GB) into `~/hf_cache`, and runs the 22 CPU tests. If `python3.11` is missing, load a
module (`module avail python`) and rerun with `PYTHON=<interpreter>`. If a teammate (Joy ran the
team's Skipjack jobs) already has a working environment, you can use theirs instead: pass
`ENV_ACTIVATE='source <their venv>/bin/activate'` in front of every `sbatch` below.

### 2. Smoke job (~15-25 min): does it run and fit?

```bash
cd ~/nlp && mkdir -p logs
sbatch ortho/skipjack/ortho_queue.sbatch --tier smoke
squeue -u $USER                      # wait until it disappears
cat logs/ortho-<jobid>.out
```

Check in the log:

* `available True` and `GPU memory: ~19.5 GiB total`. If `available False`, the default torch
  wheel does not match the driver: rerun setup with
  `TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126 bash ortho/skipjack/setup.sh`.
* `[ortho] installed orthogonal (low-rank Cayley) PEFT bridge`.
* `trainable params: 4,141,312` (A and P of 196 projections, B frozen).
* For the anchored run: `Snapshotting teacher ...` and then `Merging LoRA into base for task 1`
  with no traceback (this is the step that crashed with the shared bridge).
* The peak-memory table at the end: every row under 20000 MB.
* `== every run in this tier is done`.

Then `python -m ortho.report geometry runs`: two lines per run, `orth error` around 1e-7 or
smaller, `rotation` above 0. **Send me the log if anything here looks wrong.**

### 3. Learning-rate sweep on the dev tasks 50-54 (18 runs, ~2 jobs)

```bash
sbatch ortho/skipjack/ortho_queue.sbatch --tier lr
# when it ends, read the last lines of the log; if it says "resubmit", run the same sbatch again
python -m ortho.report lr runs
```

The report prints one rate per method (`merge` and `si_sd_replay_merge`). If it says
**AT THE EDGE** for 1e-2, extend the grid once: `sbatch ortho/skipjack/ortho_queue.sbatch --tier lr --lrs 3e-2`.

### 4. Main runs (12 runs, ~1-2 jobs)

```bash
sbatch ortho/skipjack/ortho_queue.sbatch --tier main --lr-merge <merge pick> --lr-anchored <anchored pick>
```

### 5. Controls: merged additive r = 4 (yours) and r = 8 (the base)

The base (additive r = 8, merged, both settings) is Joy's. If her runs exist with the same
settings (Qwen3-1.7B-Base, tiny subsets, seeds 41/42, anchored at micro-batch 4), copy her
`runs/symbol_qa/merge/additive/...` style directories into your `runs/` (same layout) and only
run r = 4:

```bash
sbatch ortho/skipjack/ortho_queue.sbatch --tier lr_controls --arms add_r4
python -m ortho.report lr runs
sbatch ortho/skipjack/ortho_queue.sbatch --tier controls --arms add_r4 --lr-merge <pick> --lr-anchored <pick>
# only if the r = 8 base is not available: the same two commands with --arms add_r8
```

Because the limit is one job per user, a teammate can run the controls on their own
account in parallel: everything here works from any clone.

### 6. Results

```bash
python -m ortho.report compare runs      # orth_r8 minus each control, paired by dataset and seed
python -m ortho.report geometry runs     # how far each task rotated each projection
```

To work on them locally, copy the (small) results back:
`scp -r <JHED>@login.arch.jhu.edu:~/nlp/runs ./runs_skipjack`.

With 30 items per dataset, differences of a few points are noise (about ±9 points per dataset
at 50%). Read the min/max and wins/ties/losses, not just the mean.

### Useful details

* Plan without running (shows done/todo): `python -m ortho.grid --tier main --lr-merge 1e-2 --lr-anchored 1e-2`.
* Run directories match the team's layout (`runs/<dataset>/<method>/<operator>/r8_all_qwen3-1.7b-base_T5_n6[_o50][_ub4][_lr..]/seed_<s>/`),
  so additive controls from anyone pair automatically.
* Merged checkpoints (~3.4 GB per task) are deleted after each run is scored; results,
  logs and `orth_stats.jsonl` stay. Keep them with `--keep-weights` (needs disk).
* A run cut off by the 4 h limit resumes from its last finished task on the next submit.
  A failed run is retried on the next submit; check its traceback first.
* Tests: `python -m pytest ortho/tests -q`.
