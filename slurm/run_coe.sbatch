#!/bin/bash
# One ComposeCL run (train + evaluate) on the HLTCOE grid (login2, partition `gpu`).
#
# Cluster facts (checked 2026-12-03 with sinfo / sacctmgr / scontrol):
#   partition gpu, no account needed; QoS 4gpu_tier = at most 4 GPUs of a type at once per user
#   (extra jobs simply wait in the queue). GPU types: a100 (40 or 80 GB), l40s (48 GB), v100 (32 GB, no
#   bf16: do not use), h100/h200 (QoS allows 0). Driver 580 (CUDA 13 wheels OK). Default here: one A100; override at submit time
#   with sbatch --gres=gpu:l40s:1 (make_grid.py --gres gpu:l40s:1).
#   Login node has internet; /exp/$USER is NFS (quota). /scratch exists but is root-only; node-local
#   /tmp is writable with ~120 GB free (checked 2026-12-03).
#
# One-time setup (login node): bash scripts/setup_coe.sh
#
# Submit through the planner (it sets the job name, time limit and settings):
#   python scripts/make_grid.py --tier had_smoke --platform coe --model qwen3-1.7b --submit
#
# Disk: a merged run saves a full model per task (~3.4 GB for Qwen3-1.7B). The run therefore
# writes to node-local /tmp (SCRATCH_BASE) and copies back to runs/ only files under 500 MB (results,
# logs, manifests, LoRA adapters of shared runs: ~35 MB each), then deletes its scratch copy.
#
#SBATCH --job-name=composecl
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"

COMPOSECL_ENV="${COMPOSECL_ENV:-/exp/${USER}/envs/composecl}"
export PATH="${COMPOSECL_ENV}/bin:${PATH}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_HOME="${HF_HOME:-/exp/${USER}/hf_cache}"
export HF_HUB_OFFLINE=1   # the model is prefetched; never download inside a job
MODEL="${MODEL:-Qwen/Qwen3-1.7B-Base}"
export MODEL

echo "== job ${SLURM_JOB_ID} on $(hostname) =="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python - <<'EOF'
import sys, torch
print('python', sys.executable)
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())
if not torch.cuda.is_available():
    sys.exit('CUDA is not available: check the driver against the torch wheel (see the line above).')
if not torch.cuda.is_bf16_supported():
    sys.exit('This GPU has no bf16 support (V100?): resubmit with --gres=gpu:a100:1 or gpu:l40s:1.')
EOF

python - <<'EOF'
import os, sys
from huggingface_hub import snapshot_download
try:
    snapshot_download(os.environ["MODEL"], local_files_only=True)
except Exception as err:
    sys.exit(f"{os.environ['MODEL']} is not in HF_HOME={os.environ['HF_HOME']}: "
             f"run scripts/setup_coe.sh on the login node first. ({err})")
EOF

# Write to node-local scratch, copy small files back (see the header).
FINAL_ROOT="$(realpath -m "${OUTPUT_ROOT:-runs}")"
SCRATCH_ROOT=""
SCRATCH_BASE="${SCRATCH_BASE:-/tmp}"
NEED_GB=25   # a 5-task merged run keeps up to 5 x 3.4 GB of models until it is scored
free_gb=$(df -BG --output=avail "${SCRATCH_BASE}" 2>/dev/null | tail -1 | tr -dc '0-9')
if [[ "${USE_SCRATCH:-1}" == "1" && -w "${SCRATCH_BASE}" && "${free_gb:-0}" -ge "${NEED_GB}" ]]; then
  SCRATCH_ROOT="${SCRATCH_BASE}/${USER}/composecl/${SLURM_JOB_ID}"
  mkdir -p "${SCRATCH_ROOT}"
  RUN_ROOT="${SCRATCH_ROOT}"
else
  RUN_ROOT="${FINAL_ROOT}"
  echo "== WARNING: no writable ${SCRATCH_BASE} with ${NEED_GB} GB free (${free_gb:-?} GB); writing to ${FINAL_ROOT} =="
fi
echo "== run root: ${RUN_ROOT} =="
copy_back() {
  if [[ -n "${SCRATCH_ROOT}" ]]; then
    mkdir -p "${FINAL_ROOT}"
    rsync -a --max-size=500M "${SCRATCH_ROOT}/" "${FINAL_ROOT}/" || true
    rm -rf "${SCRATCH_ROOT}"
    echo "== copied results to ${FINAL_ROOT} (files over 500 MB, i.e. merged models, not kept) =="
  fi
}

mkdir -p logs
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 30 \
  > "logs/gpu_${SLURM_JOB_ID}.csv" &
SAMPLER=$!
trap 'kill "${SAMPLER}" 2>/dev/null || true; copy_back' EXIT

OPERATOR="${OPERATOR:-additive}"
args=(--dataset "${DATASET:-symbol_qa}" --method "${METHOD:-vanilla}"
      --operator "${OPERATOR}" --rank "${RANK:-8}" --n-tasks "${N_TASKS:-5}"
      --placement "${PLACEMENT:-all}" --seed "${SEED:-41}" --lr "${LR:-5e-4}"
      --model "${MODEL}" --output-root "${RUN_ROOT}")
if [[ "${OPERATOR}" == "sparse" ]]; then
  args+=(--group-size "${GROUP_SIZE:-2}" --top-k "${TOP_K:-1}")
fi
if [[ "${FINAL_ONLY:-0}" == "1" ]]; then
  args+=(--final-only)
fi
if [[ -n "${ITEMS_PER_TASK:-}" ]]; then
  args+=(--items-per-task "${ITEMS_PER_TASK}")
fi
if [[ -n "${TASK_OFFSET:-}" ]]; then
  args+=(--task-offset "${TASK_OFFSET}")
fi
if [[ "${PRUNE_CHECKPOINTS:-0}" == "1" ]]; then
  args+=(--prune-checkpoints)
fi

echo "== python scripts/run_experiment.py ${args[*]} =="
python scripts/run_experiment.py "${args[@]}"
python scripts/peak_memory.py "${RUN_ROOT}" --newest 2 || true
