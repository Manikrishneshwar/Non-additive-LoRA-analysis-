# Polynomial: run results

The per-run files behind [docs/POLYNOMIAL_RESULTS.md](../../docs/POLYNOMIAL_RESULTS.md). Small JSON only, no adapters or model weights.

```
runs/polynomial/tiny/<dataset>/vanilla/<operator>/r8_all_qwen3-1.7b-base_T5_n6/seed_<s>/
```

12 runs: 3 datasets (Symbol-QA, LLM-QA, Real-QA) x 2 seeds (41, 42) x 2 arms (polynomial r = 8 with lambda = 0.25, and additive r = 8 as its control). Tiny scale (5 tasks x 6 items), vanilla training, learning rate 5e-4 for both arms, Qwen3-1.7B-Base. Both arms ran on the same machine, an NVIDIA RTX 4060 (8 GB) on Windows, with the team's pinned code and the polynomial operator already on main.

Anchored (`si_sd_replay`) runs: N/A, not finished (replay generation took over an hour per run on this GPU).

Each run folder has the same files as runs/sparse: `manifest.json`, `stages.jsonl`, `results/seed_<s>/results.json` (with the per-question `detail_log`), `hyperparameters.json`, `mem_log.jsonl`, and the training config and timing.

To rerun one cell:

```
python scripts/run_experiment.py --dataset llm_qa --method vanilla --operator polynomial --rank 8 \
  --n-tasks 5 --items-per-task 6 --placement all --seed 41 --lr 5e-4 --model Qwen/Qwen3-1.7B-Base \
  --prune-checkpoints --output-root runs
```
