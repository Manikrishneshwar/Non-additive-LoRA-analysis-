#!/usr/bin/env bash
# One-time setup on the class cluster's LOGIN node (it has internet; compute-node internet is
# unstated, so everything is downloaded here). Safe to rerun.
#
#   cd ~/composecl_sparse && bash scripts/skipjack_setup.sh
#
# Builds a Python 3.11 venv from requirements.lock.txt (the exact packages the grid 1 runs
# use, torch 2.11.0 with CUDA 13 wheels), pins the upstream ComposeCL checkout, and
# prefetches the model into HF_HOME so jobs fail fast instead of downloading.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
MODEL="${MODEL:-Qwen/Qwen3-1.7B-Base}"
VENV="${VENV:-$HOME/venvs/composecl}"
export HF_HOME="${HF_HOME:-$HOME/hf_cache}"

type module >/dev/null 2>&1 || source /etc/profile.d/lmod.sh 2>/dev/null || true
module load python/3.11.9
mkdir -p logs "$(dirname "$VENV")" "$HF_HOME"
[[ -d "$VENV" ]] || python3 -m venv "$VENV"
source "$VENV/bin/activate"
python -m pip install --quiet --upgrade pip
python -m pip install --quiet -r requirements.lock.txt
bash scripts/bootstrap_upstream.sh
python - <<PY
import os, torch, transformers, peft
from huggingface_hub import snapshot_download
print('python', os.sys.version.split()[0], '| torch', torch.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__)
path = snapshot_download("${MODEL}")
print('model cached at', path)
PY
du -sh "$HF_HOME" "$VENV" | sed 's/^/size: /'
echo "setup done. Next: check a slice (a job), then: sbatch slurm/worker_skipjack.sbatch"
