#!/usr/bin/env bash
# One-time setup on the Skipjack LOGIN node (it has internet; compute nodes may not).
# Run from the repository root:   bash ortho/skipjack/setup.sh
#
# Does: pins upstream ComposeCL into third_party/, makes a Python venv with upstream's
# pinned requirements (peft 0.19.1, transformers 5.6.2, torch 2.11.0), downloads
# Qwen3-1.7B-Base into HF_HOME, and runs the CPU tests of the orthogonal arm.
#
# Settings (environment variables, all optional):
#   VENV=~/venvs/composecl          where the venv goes
#   PYTHON=python3.11               interpreter for the venv (3.11 is what upstream used)
#   HF_HOME=~/hf_cache              model cache (~3.5 GB for Qwen3-1.7B-Base)
#   TORCH_INDEX_URL=...             install torch from this index first, e.g.
#                                   https://download.pytorch.org/whl/cu126 if the smoke job
#                                   reports torch.cuda.is_available() == False (driver too old
#                                   for the default CUDA 13 wheel)
# If a teammate already has a working environment on Skipjack, you can skip the venv part
# and pass ENV_ACTIVATE to the job instead (see ortho/README.md).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
VENV="${VENV:-$HOME/venvs/composecl}"
PYTHON="${PYTHON:-python3.11}"
export HF_HOME="${HF_HOME:-$HOME/hf_cache}"
MODEL="${MODEL:-Qwen/Qwen3-1.7B-Base}"

echo "== 1/4 upstream ComposeCL (pinned)"
bash scripts/bootstrap_upstream.sh

echo "== 2/4 Python environment: $VENV"
if ! command -v "$PYTHON" >/dev/null; then
  echo "$PYTHON not found. Try 'module avail python' / 'module load python/3.11' (or conda),"
  echo "then rerun with PYTHON=<that interpreter>."; exit 1
fi
if [[ ! -x "$VENV/bin/python" ]]; then
  "$PYTHON" -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --upgrade pip
if [[ -n "${TORCH_INDEX_URL:-}" ]]; then
  python -m pip install torch==2.11.0 --index-url "$TORCH_INDEX_URL"
fi
python -m pip install -r third_party/compose-cl/requirements.txt -r requirements-dev.txt
python -c "import torch, peft, transformers; print('torch', torch.__version__, 'cuda build', torch.version.cuda, '| peft', peft.__version__, '| transformers', transformers.__version__)"

echo "== 3/4 model $MODEL into HF_HOME=$HF_HOME"
mkdir -p "$HF_HOME"
python -c "from huggingface_hub import snapshot_download as d; print(d('$MODEL'))"

echo "== 4/4 CPU tests of the orthogonal arm"
python -m pytest ortho/tests -q -p no:cacheprovider

mkdir -p logs
cat <<EOF

Setup done. Submit jobs from $ROOT with, for example:
  ENV_ACTIVATE='source $VENV/bin/activate' HF_HOME=$HF_HOME sbatch ortho/skipjack/ortho_queue.sbatch --tier smoke
(see ortho/README.md for the full sequence)
EOF
