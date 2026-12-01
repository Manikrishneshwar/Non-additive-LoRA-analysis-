#!/bin/bash
#SBATCH --job-name=composecl-update
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
# Adjust SBATCH directives to your cluster's GPU allocation syntax, partitions,
# account, and wall-time limits. Run mkdir -p logs before sbatch.
cd "${SLURM_SUBMIT_DIR}"
export TOKENIZERS_PARALLELISM=false
# Ensure HF_HOME points to an accessible model cache on your HPC.
python scripts/run_experiment.py --dataset "${DATASET:-symbol_qa}" \
  --method "${METHOD:-vanilla}" --operator "${OPERATOR:-additive}" \
  --rank "${RANK:-32}" --n-tasks "${N_TASKS:-10}" \
  --placement "${PLACEMENT:-all}" --seed "${SEED:-41}"
