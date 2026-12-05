#!/bin/bash
# The worker (slurm/worker.sbatch) on a FULL A100 of JHU's ARCH cluster (partition a100, billed to
# the lab account bvandur1_blabscify, QOS jhu2). Anchored (si_sd_replay) runs peak at ~30 GB of
# GPU memory, so they cannot run on the 20 GB MIG slices of interactive_gpu; two fit an 80 GB A100.
#
# Results go to their OWN tree (OUTPUT_ROOT, default runs_a100) and are used in tables only if
# the first work-list item (a vanilla run that also exists on the CLSP A100) passes:
#   python scripts/parity_check.py parity_ref/symbol_vanilla_add_r8_s41.json \
#     runs_a100/symbol_qa/vanilla/additive/r8_all_qwen3-1.7b-base_T5_n6/seed_41/results/seed_41/results.json
# Submit (the account/QOS are on the command line because other jobs use other accounts):
#   sbatch -p a100 -A bvandur1_blabscify -q jhu2 --gres=gpu:a100:1 -c 8 --mem=48G -t 04:00:00 \
#     --export=ALL,WORKLIST=worklist/a100/items.txt slurm/worker_arch_a100.sbatch
#
#SBATCH --job-name=worker-a100
#SBATCH --partition=a100
#SBATCH --account=bvandur1_blabscify
#SBATCH --qos=jhu2
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=logs/worker-a100-%j.out
export RUNNER="${RUNNER:-slurm/run_skipjack.sbatch}"
export WORKLIST="${WORKLIST:-worklist/a100/items.txt}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-/projects/bvandur1/snapaug1/composecl_sparse/runs_a100}"
export CONC="${CONC:-2}" HOURS="${HOURS:-4}" SAFETY_S="${SAFETY_S:-1800}"
export ENV_ACTIVATE="${ENV_ACTIVATE:-module load python/3.11.9 && source \$HOME/venvs/composecl/bin/activate}"
exec bash slurm/worker.sbatch
