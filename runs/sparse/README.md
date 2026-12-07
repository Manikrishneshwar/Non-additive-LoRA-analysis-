# Sparse decomposition: run results and metadata

The per-run results behind [docs/RESULTS.md](../../docs/RESULTS.md) and [docs/route_audit.md](../../docs/route_audit.md): the sparse decomposition arms and the additive controls they are compared with (Sathvik Napa). 377 runs, 222 MB, small JSON only.

```
runs/sparse/
  tiny/   5 tasks x 6 items per task (data_subsets/*_T5_n6_s0), full A100 runs
  mid/    5 tasks, every item of each task, full A100 runs
    <dataset>/<method>/<operator>/<run>/seed_<s>/        e.g. symbol_qa/si_sd_replay/sparse/r8_all_qwen3-1.7b-base_T5_n6_g2k1_lr0.001/seed_41/
```

| Scale | Runs | What they are |
|---|---|---|
| tiny | 172 | report scale (tasks 0 to 4): the runs `results_table.py --scale tiny` reads. Additive `vanilla`, `si_sd_replay`, `merge` and `si_sd_replay_merge`; sparse `vanilla` and `si_sd_replay` |
| tiny | 48 | dev runs on tasks 50 to 54 (`task_offset` 50), which picked the learning rates |
| tiny | 1 | a two-task smoke run |
| mid | 156 | report scale: additive and sparse, `vanilla` and `si_sd_replay`, including the balanced router (`route_balance`) and the two-groups-active arm under both methods |

## Files in each run folder

| File | Holds |
|---|---|
| `manifest.json` | the arm and its data: dataset, method, operator, rank, group size, top-k, learning rate, seed, tasks, items per task, subset |
| `results/seed_<s>/results.json` | final, immediate and forgetting accuracy, and per-question answers after every task (`detail_log`), which the paired intervals read |
| `results/seed_<s>/hyperparameters.json` | the full training arguments |
| `results/seed_<s>/mem_log.jsonl`, `checkpoints/seed_<s>/mem_log.jsonl` | GPU memory per stage (peak memory in Table 2) |
| `checkpoints/seed_<s>/train_config.json`, `train_timing.json`, `stages.jsonl` | training settings, timing, stage log |
| `checkpoints/seed_<s>/after_task_<t>/route_stats.json` | sparse runs only: how often each group was routed to, per module, after task t (the routing audit's input) |

## What is not here

- Model copies and adapter weights, tokenizer files, replay data and the per-task `_rows` caches. They are large or come back from a rerun, and none of the tables or the audit reads them; `.gitignore` keeps weights out.
- Runs on a 40 GB slice (the interactive pilot): diagnostic only, never in the tables.
- 23 tiny-scale runs that did not finish (no `results.json`).
- 9 tiny-scale runs that exist twice (the same cell run on two full A100 machines). One copy is kept, the first, which is what `results_table.py` does when two trees hold the same key.
- Results from the other operators. They live on their owners' branches (see docs/RESULTS.md, section 7).

## Paths

The metadata files held absolute paths on the machines the runs trained on, with account names. They are rewritten to repo-relative paths (`data_dir` to `data_subsets/...`). `output_dir` and `checkpoint_dir` fields show where each run wrote at the time, relative to the working directory, and not where the files sit now. Nothing else in the files was changed.

## Rebuild the tables and the audit

```bash
python scripts/results_table.py runs/sparse/tiny --scale tiny --out results/main_table
python scripts/results_table.py runs/sparse/mid  --scale mid  --out results/main_table_mid
python scripts/route_audit.py   runs/sparse/tiny runs/sparse/mid --out docs/route_audit
```

These reproduce the tables in docs/RESULTS.md (172 tiny and 156 mid runs) and the 164-run routing audit, byte for byte.

## Adding runs

Copy only the files listed above, with paths made repo-relative, into `runs/sparse/<scale>/` under the same layout. Other folders under `runs/` stay ignored.
