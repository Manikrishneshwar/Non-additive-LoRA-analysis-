#!/bin/bash
# Runs once, after the hadamard dev-task LR sweep (submit with --dependency=afterany:<sweep jobs>).
# Decision 2026-12-03 (docs/HADAMARD_PIPELINE.md section 8):
#   * any sweep job not COMPLETED          -> do nothing, report, stop
#   * pick_lr asks to extend               -> submit had_lr at that rate (L40S allowed), stop
#   * pick_lr names a rate, no extension   -> submit phase 3 (--tier hadamard) at that rate on A100
#   * no pick and no extension             -> do nothing, report, stop
# Needs: SWEEP_JOBS (colon-separated job ids: commas would split sbatch's --export list), REPO.
#SBATCH -J watch-had-lr
#SBATCH -p cpu
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
cd "$REPO"
export PATH=/exp/$USER/envs/composecl/bin:$PATH
COMMON=(--scale tiny --datasets all --platform coe --model qwen3-1.7b --skip-done)

JOBS=${SWEEP_JOBS//:/,}
echo "== $(date) watcher for sweep jobs $JOBS"
sacct -X -n -j "$JOBS" --format=JobID,JobName%40,State%12,Elapsed
bad=$(sacct -X -n -P -j "$JOBS" --format=JobID,State | awk -F'|' '$2 != "COMPLETED"')
if [ -n "$bad" ]; then
    echo "STOP: not every sweep job completed; resubmit with --skip-done and pick by hand:"
    echo "$bad"
    exit 1
fi

python scripts/pick_lr.py runs --min-acq 0.10
decision=$(python scripts/pick_lr.py runs --min-acq 0.10 --json | python -c '
import json, sys
rows = [json.loads(l) for l in sys.stdin]
rows = [r for r in rows if r["operator"] == "hadamard" and r["rank"] == 8]
if len(rows) != 1:
    print("none none"); sys.exit()
r = rows[0]
print(r["pick"] if r["pick"] is not None else "none", r["extend"] if r["extend"] is not None else "none")')
read -r pick extend <<< "$decision"
echo "== decision: pick=$pick extend=$extend"

if [ "$extend" != "none" ]; then
    echo "== extending the sweep to $extend (on L40S); phase 3 NOT submitted. Re-run pick_lr afterwards."
    python scripts/make_grid.py --tier had_lr --lrs "$extend" "${COMMON[@]}" --gres gpu:l40s:1 --submit
elif [ "$pick" != "none" ]; then
    echo "== gate passed at $pick: submitting phase 3 on A100"
    python scripts/make_grid.py --tier hadamard --lrs "$pick" "${COMMON[@]}" --submit
else
    echo "STOP: no rate passes the acquisition gate and no extension suggested; decide by hand."
    exit 1
fi
echo "== $(date) done"
