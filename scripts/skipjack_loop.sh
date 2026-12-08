#!/usr/bin/env bash
# Keep ONE class-cluster worker going until the work list is empty.
#
# The QoS allows one job (pending or running) per user, so workers cannot be chained with
# --dependency and scrontab is disabled: something has to submit the next worker when one
# ends. This loop does that. It only sleeps inside `sbatch --wait`, so run it in tmux on a
# login node (ask the cluster admins first if the login-node policy is unclear):
#
#   tmux new -s skipjack
#   cd ~/composecl_sparse && bash scripts/skipjack_loop.sh worklist/core/items.txt
#
# Stops when every run is claimed, or after 3 workers in a row that end within 5 minutes
# (a broken environment, not a queue problem).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
LIST="${1:?usage: skipjack_loop.sh WORKLIST}"
CLAIMS="$(dirname "$LIST")/claims"
DONE="$(dirname "$LIST")/done"
mkdir -p "$CLAIMS" "$DONE"
quick=0
while :; do
  # No worker runs between iterations, so a claim with no result marker is stale (a run that
  # was killed at a time limit): give it back so the next worker retries it. A run that FAILED
  # (done/N.fail_rc*) stays failed: read its log, fix the cause, and delete the claim and the
  # marker by hand to retry it.
  for c in "$CLAIMS"/*; do
    [[ -d "$c" ]] || continue
    i="$(basename "$c")"
    compgen -G "$DONE/$i.*" > /dev/null || rmdir "$c"
  done
  left=$(( $(grep -c . "$LIST") - $(find "$CLAIMS" -mindepth 1 -maxdepth 1 | wc -l) ))
  (( left > 0 )) || { echo "[$(date +%T)] every run is claimed; done"; break; }
  echo "[$(date +%T)] ${left} runs left; submitting a worker"
  t0=$(date +%s)
  sbatch --wait --time=04:00:00 --cpus-per-task=6 --mem=12G \
         --export=ALL,WORKLIST="$LIST",CONC=1,HOURS=4,SAFETY_S=2700 slurm/worker_skipjack.sbatch
  if (( $(date +%s) - t0 < 300 )); then quick=$(( quick + 1 )); else quick=0; fi
  (( quick < 3 )) || { echo "[$(date +%T)] 3 workers ended within 5 minutes; stopping"; break; }
done
