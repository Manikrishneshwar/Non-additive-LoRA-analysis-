#!/bin/bash
# Realized rank of hadamard's shared-setting updates (phase 4, docs/HADAMARD_PIPELINE.md).
# CPU only. Writes realized_rank.json into each run dir; summary goes to the log.
# Override RUNS (space-separated run dirs) or RR_ARGS to change scope.
#SBATCH -J realized-rank
#SBATCH -p cpu
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
cd "${REPO:-$SLURM_SUBMIT_DIR}"
export PATH=/exp/$USER/envs/composecl/bin:$PATH
export HF_HOME="${HF_HOME:-/exp/$USER/hf_cache}" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
RUNS=${RUNS:-$(ls -d runs/*/{vanilla,si_sd_replay}/hadamard/r8_all_qwen3-1.7b-base_T5_n6_lr0.01/seed_4[12])}
RR_ARGS=${RR_ARGS:---tasks 4 --layers 0 13 27}
echo "== $(date) realized_rank on $(echo $RUNS | wc -w) runs, args: $RR_ARGS"
# shellcheck disable=SC2086
python scripts/realized_rank.py $RUNS $RR_ARGS
echo "== $(date) done"
