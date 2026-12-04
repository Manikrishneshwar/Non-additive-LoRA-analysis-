#!/bin/bash
# Run one tier of the orthogonal arm as a queue inside ONE Skipjack job.
#
#   mkdir -p logs
#   ENV_ACTIVATE='source ~/venvs/composecl/bin/activate' sbatch ortho/skipjack/ortho_queue.sbatch --tier smoke
#
# Every argument is passed to `python -m ortho.grid ... --run` (see that file for tiers).
# Skipjack's class QOS allows one job per user (queued or running) and 4 h per job: the queue
# skips finished runs, starts nothing it has no time for, and resumes a cut-off run from its
# last finished task, so resubmit the same command until the log ends with
# "every run in this tier is done".
#
# Partition and resources follow the course page and the team's slurm/run_skipjack.sbatch:
# one A100 MIG 2g.20gb slice, 3 CPUs x 2000 MB (the cluster bills CPUs and memory too).
#
#SBATCH --job-name=ortho
#SBATCH --partition=interactive_gpu
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=6G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

set +u
if [[ -n "${ENV_ACTIVATE:-}" ]]; then
  eval "${ENV_ACTIVATE}"
elif [[ -f "${VENV:-$HOME/venvs/composecl}/bin/activate" ]]; then
  source "${VENV:-$HOME/venvs/composecl}/bin/activate"
else
  source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
  conda activate "${CONDA_ENV:-composecl}"
fi
set -u

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export HF_HOME="${HF_HOME:-$HOME/hf_cache}"
export MODEL="${MODEL:-Qwen/Qwen3-1.7B-Base}"

echo "== job ${SLURM_JOB_ID:-local} on $(hostname), args: $*"
nvidia-smi -L || true
python - <<'EOF' || exit 1
import sys, torch
print('torch', torch.__version__, 'cuda build', torch.version.cuda, 'available', torch.cuda.is_available())
if not torch.cuda.is_available():
    sys.exit('no usable GPU: reinstall torch for this driver (TORCH_INDEX_URL in ortho/skipjack/setup.sh)')
free, total = torch.cuda.mem_get_info()
print(f'GPU memory: {total / 2**30:.1f} GiB total, {free / 2**30:.1f} GiB free')
EOF
python - <<'EOF' || exit 1
import os, sys
from huggingface_hub import snapshot_download
try:
    snapshot_download(os.environ['MODEL'], local_files_only=True)
except Exception as err:
    sys.exit(f"{os.environ['MODEL']} not in HF_HOME={os.environ['HF_HOME']}: run ortho/skipjack/setup.sh "
             f"on the login node first ({err})")
EOF
export HF_HUB_OFFLINE=1  # the model is cached; never hang on a download inside the job

python -m ortho.grid "$@" --run
status=$?

echo "== peak GPU memory of the newest logs (a 2g.20gb slice has ~20000 MB)"
python scripts/peak_memory.py runs --limit-mb 20000 --newest 6 || true
exit $status
