#!/bin/bash
# Run a queue of ComposeCL runs one after another inside ONE Skipjack job.
#
# Skipjack's interactive_gpu_qos allows one job per user (queued or running) and caps a
# job at 4 h, so submitting every run separately means waiting for each to finish. This
# script works through a queue file written by make_grid.py --queue:
#
#   python scripts/make_grid.py --tier moment --scale tiny --datasets all --platform skipjack \
#       --model qwen3-1.7b --anchored-micro-batch 4 --queue queues/moment.txt
#   mkdir -p logs && sbatch slurm/run_queue_skipjack.sbatch queues/moment.txt
#
# Each line is `name|<results.json path under the output root>|KEY=VALUE ...`. A run whose
# results.json exists is skipped, so resubmitting the same command continues the queue.
# No run is started with less than QUEUE_RESERVE_MIN minutes (default 40) left on the
# job; a run cut off anyway resumes from its last finished task next time (upstream
# auto-resume). Each run goes through slurm/run_skipjack.sbatch, so it is set up exactly
# like a run submitted on its own (ENV_ACTIVATE, HF_HOME, MODEL, OUTPUT_ROOT as there).
#
#SBATCH --job-name=composecl-queue
#SBATCH --partition=interactive_gpu
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=6G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail  # not -e: one failed run must not stop the rest of the queue
cd "${SLURM_SUBMIT_DIR:-.}"

QUEUE="${1:?usage: sbatch slurm/run_queue_skipjack.sbatch QUEUE_FILE}"
RUNNER="${QUEUE_RUNNER:-slurm/run_skipjack.sbatch}"
RESERVE_MIN="${QUEUE_RESERVE_MIN:-40}"
ROOT="${OUTPUT_ROOT:-runs}"
[[ -f "${QUEUE}" ]] || { echo "queue file not found: ${QUEUE}"; exit 2; }

minutes_left() {  # from Slurm's TimeLeft ([D-]HH:MM:SS or MM:SS); no job -> unlimited
  local t d=0 h=0 m=0 a b c
  t=$(squeue -h -j "${SLURM_JOB_ID:-none}" -o %L 2>/dev/null) || t=""
  if [[ -z "${t}" || "${t}" == INVALID || "${t}" == UNLIMITED || "${t}" == NOT_SET ]]; then
    echo 99999; return
  fi
  if [[ "${t}" == *-* ]]; then d=${t%%-*}; t=${t#*-}; fi
  IFS=: read -r a b c <<< "${t}"
  if [[ -n "${c}" ]]; then h=${a}; m=${b}; else m=${a}; fi
  echo $(( 10#${d} * 1440 + 10#${h} * 60 + 10#${m} ))
}

done_n=0 ran=0 failed=0 skipped_time=0
while IFS='|' read -r name done_rel envs <&3; do
  [[ -z "${name}" || "${name}" == \#* ]] && continue
  if [[ -f "${ROOT}/${done_rel}" ]]; then
    echo "== done already: ${name}"; done_n=$((done_n + 1)); continue
  fi
  left=$(minutes_left)
  if (( left < RESERVE_MIN )); then
    echo "== ${left} min left (< ${RESERVE_MIN}): not starting ${name}"
    skipped_time=$((skipped_time + 1)); continue
  fi
  echo "== run: ${name} (${left} min left) =="
  # shellcheck disable=SC2086  # KEY=VALUE words, no spaces inside values
  if env ${envs} bash "${RUNNER}" < /dev/null; then
    ran=$((ran + 1))
  else
    echo "== FAILED: ${name} (see the output above)"; failed=$((failed + 1))
  fi
done 3< "${QUEUE}"

echo "== queue ${QUEUE}: ${ran} ran, ${failed} failed, ${done_n} already done, ${skipped_time} left for the next job"
if (( failed > 0 )); then
  echo "== check the failed run(s) before resubmitting: a resubmit retries them"
fi
if (( skipped_time > 0 || failed > 0 )); then
  echo "== resubmit to continue: sbatch slurm/run_queue_skipjack.sbatch ${QUEUE}"
else
  echo "== every run in the queue is done"
fi
