# Multiplicative (Hadamard): run results and metadata

The per-run results behind the Hadamard rows of [docs/RESULTS.md](../../docs/RESULTS.md) (Ryan Binder). 145 runs, about 37 MB, small JSON only. Runbook and decision log: [docs/HADAMARD_PIPELINE.md](../../docs/HADAMARD_PIPELINE.md).

```
runs/hadamard/
  tiny/    5 tasks x 6 items per task (data_subsets/*_T5_n6_s0): report runs and dev-task runs
  mid/     5 tasks, every item of each task
  smoke/   phase-0 pairs: hadamard and additive r = 8, 2 tasks, Symbol-QA (the same-GPU cost comparison)
  parity/  additive r = 8, vanilla, 5e-4, seed 41: the HLTCOE cells checked against runs/sparse/tiny
    <dataset>/<method>/<operator>/<run>/seed_<s>/
```

| Folder | Runs | What they are |
|---|---|---|
| tiny | 42 | report runs (tasks 0 to 4), 3 datasets x 2 seeds per cell. At the picked rates: vanilla 5e-3, si_sd_replay 1e-2, merge 2e-2, si_sd_replay_merge 2e-2. Superseded, kept for the record: vanilla, merge and si_sd_replay_merge at 1e-2 (run before the per-method and merged picks; never used in a table) |
| tiny | 78 | dev runs on tasks 50 to 54 (`task_offset` 50, seed 41) that picked the rates: 5e-4 to 2e-2 shared, 5e-4 to 4e-2 merged |
| mid | 18 | vanilla 5e-3 and si_sd_replay 1e-2 (the picked rates), and si_sd_replay 5e-3 (the rate check; sensitivity only) |
| smoke | 4 | `had_r8` and `add_r8`, si_sd_replay and si_sd_replay_merge, 2 tasks |
| parity | 3 | bit-identical to Sathvik's cells (accuracy matrix, metrics, 150 of 150 answers): HLTCOE results share the team's tables |

## Hardware

HLTCOE grid, A100-PCIE-40GB, except some dev runs at 2e-3 and above, which ran on L40S (dev runs report no cost; see the decision log, Dec 3). Every report run, mid run and smoke pair ran on A100.

## Files in each run folder

As in [runs/sparse/README.md](../sparse/README.md): `manifest.json`, `stages.jsonl`, `results/seed_<s>/results.json` (with the per-question `detail_log`), `hyperparameters.json`, `mem_log.jsonl` and the training config and timing. Shared runs with a realized-rank measurement also hold `realized_rank.json` (`scripts/realized_rank.py`). Absolute paths are rewritten to repo-relative ones; `output_dir` and `checkpoint_dir` show where each run wrote at the time.

Not here: adapters, merged models, tokenizers, replay data. A rerun brings them back.

## Rebuild

```bash
python scripts/results_table.py runs/sparse/tiny runs/hadamard/tiny --scale tiny --out results/main_table
python scripts/results_table.py runs/sparse/mid  runs/hadamard/mid  --scale mid  --out results/main_table_mid
python scripts/pick_lr.py runs/hadamard/tiny --min-acq 0.10 --methods vanilla     # and each other method
```
