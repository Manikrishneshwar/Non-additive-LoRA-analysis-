#!/usr/bin/env bash
# One-time setup on the HLTCOE grid login node (it has internet; compute jobs run offline).
#   bash scripts/setup_coe.sh
# Creates a Python 3.11 env at $COMPOSECL_ENV (default /exp/$USER/envs/composecl), pins the
# upstream ComposeCL source, installs its pinned requirements, and prefetches the backbone
# into $HF_HOME (default /exp/$USER/hf_cache). Safe to re-run: finished steps are skipped.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_DIR="${COMPOSECL_ENV:-/exp/${USER}/envs/composecl}"
export HF_HOME="${HF_HOME:-/exp/${USER}/hf_cache}"
MODEL="${MODEL:-Qwen/Qwen3-1.7B-Base}"

bash "$ROOT/scripts/bootstrap_upstream.sh"

if [[ ! -x "$ENV_DIR/bin/python" ]]; then
  module load anaconda3/2024.2
  conda create -y -p "$ENV_DIR" -c conda-forge --override-channels python=3.11
fi
"$ENV_DIR/bin/python" -m pip install -q -r "$ROOT/third_party/compose-cl/requirements.txt" \
  -r "$ROOT/requirements-dev.txt"

"$ENV_DIR/bin/python" - <<PY
from huggingface_hub import snapshot_download
print('model at', snapshot_download('$MODEL'))
PY

cd "$ROOT" && "$ENV_DIR/bin/python" -m pytest tests -q
echo "Setup done. Plan the first job with:"
echo "  $ENV_DIR/bin/python scripts/make_grid.py --tier had_smoke --platform coe --model qwen3-1.7b"
