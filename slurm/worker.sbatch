#!/bin/bash
# A worker: ONE queued GPU job that runs many experiment runs back to back, CONC at a time.
#
# Why: on a busy cluster every single-run job waits in the queue again, although a tiny run
# needs only ~4 GB and 1-20 minutes. A worker waits once, keeps its GPU for hours, and runs
# the work list through it. Several workers share one list: a run is claimed atomically
# (mkdir), and the single-run job that was queued for it is cancelled when the worker takes
# it (or the run is skipped if that job already started or finished), so nothing runs twice.
#
# Usage (from the repo root on the grid):
#   python scripts/make_worklist.py --out worklist/items.txt      # from the queued jobs
#   for i in 1 2 3; do sbatch slurm/worker.sbatch; done
#   sbatch --export=ALL,CONC=3 slurm/worker.sbatch               # 3 runs per GPU instead of 2
#   RUNNER=slurm/run_skipjack.sbatch sbatch ...                   # another cluster's run script
#
# A run whose log stays silent for STALL_S (default 30 min) is killed and given back once; a
# second stall on the same run marks it failed (done/N.fail_stall); two stalls in a row end the
# worker. A worker is "one slot, one claim": a stalled claim is released and retried elsewhere.
#
# A run is slower while it shares the GPU, so wall-clock from worker runs is not a cost
# measurement; cost comes from the dedicated timing job (train_timing.json). Peak memory is
# measured per process (mem_log.jsonl), so sharing does not change it.
#
#SBATCH --job-name=worker
#SBATCH --partition=gpu-a100
#SBATCH --account=a100acct
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --no-requeue
# e04 and e05 had no working CUDA (no nvidia-fabricmanager); jobs there trained on CPU.
#SBATCH --exclude=e04,e05
#SBATCH --output=logs/worker-%j.out
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"

LIST="${WORKLIST:-worklist/items.txt}"
RUNNER="${RUNNER:-slurm/run_operator.sbatch}"
CONC="${CONC:-2}"
HOURS="${HOURS:-8}"
SAFETY_S="${SAFETY_S:-2100}"   # stop starting runs this long before the time limit
STAGGER_S="${STAGGER_S:-20}"   # model loads of the first runs would otherwise hit the disk together
STALL_S="${STALL_S:-1800}"     # kill a run whose log has been silent this long (a hung GPU step)
WORKER="${SLURM_JOB_ID:-local$$}"
CLAIMS="$(dirname "$LIST")/claims"
DONE="$(dirname "$LIST")/done"
mkdir -p "$CLAIMS" "$DONE" logs
START=$(date +%s)
LIMIT_S=$(( HOURS * 3600 - SAFETY_S ))
echo "== worker ${WORKER} on $(hostname): ${CONC} at a time, list ${LIST}, runner ${RUNNER} =="

mtime() { stat -c %Y "$1" 2>/dev/null || stat -f %m "$1" 2>/dev/null || echo 0; }

# Run one item and return its exit code, or 124 if its log stayed silent for STALL_S and it was
# killed. (a slice-lane worker 2519105 sat 4 h on the first step of one run, GPU memory frozen, log
# silent, and the whole 4 h job was lost with nothing to show for it.)
run_item() {
  local envs="$1" idx="$2" log="$3" pid
  if command -v setsid > /dev/null; then       # own process group, so the whole run can be killed
    setsid env ${envs//,/ } "SLURM_JOB_ID=${WORKER}_${idx}" bash "${RUNNER}" > "${log}" 2>&1 &
  else
    env ${envs//,/ } "SLURM_JOB_ID=${WORKER}_${idx}" bash "${RUNNER}" > "${log}" 2>&1 &
  fi
  pid=$!
  while kill -0 "${pid}" 2> /dev/null; do
    sleep 2
    if (( $(date +%s) - $(mtime "${log}") > STALL_S )) && kill -0 "${pid}" 2> /dev/null; then
      kill -TERM -- "-${pid}" 2> /dev/null || pkill -TERM -P "${pid}" 2> /dev/null
      kill -TERM "${pid}" 2> /dev/null; sleep 10
      kill -KILL -- "-${pid}" 2> /dev/null || pkill -KILL -P "${pid}" 2> /dev/null
      kill -KILL "${pid}" 2> /dev/null; wait "${pid}" 2> /dev/null
      return 124
    fi
  done
  wait "${pid}"
}

# Print "idx|jobid|name|envs" for the next unclaimed run, or return 1 when none is left.
claim() {
  local idx jobid name envs state final
  while IFS='|' read -r idx jobid name envs; do
    [[ -z "${idx}" ]] && continue
    [[ -e "${DONE}/stall.${idx}.${WORKER}" ]] && continue   # stalled on this worker: not again here
    mkdir "${CLAIMS}/${idx}" 2>/dev/null || continue        # atomic: one worker wins
    state=""                                                # jobid "-": no queued job to reconcile
    [[ "${jobid}" != "-" ]] && state="$(squeue -h -j "${jobid}" -o %T 2>/dev/null | head -1)"
    case "${state}" in
      PENDING) scancel "${jobid}" 2>/dev/null ;;            # we take it over
      "")      if [[ "${jobid}" != "-" ]]; then
                 final="$(sacct -j "${jobid}" -X -n -P -o State 2>/dev/null | head -1)"
                 if [[ "${final}" == COMPLETED* ]]; then echo "#${idx} done by its own job" >&2; continue; fi
               fi ;;
      *)       echo "#${idx} already started as job ${jobid} (${state})" >&2; continue ;;
    esac
    printf '%s|%s|%s|%s\n' "${idx}" "${jobid}" "${name}" "${envs}"
    return 0
  done < "${LIST}"
  return 1
}

slot() {
  local s="$1" item idx jobid name envs log rc stalls=0 n
  while (( $(date +%s) - START < LIMIT_S )) && [[ ! -e "${DONE}/stop_${WORKER}" ]]; do
    item="$(claim)" || break
    IFS='|' read -r idx jobid name envs <<< "${item}"
    log="logs/${name}-${WORKER}_${idx}.out"
    echo "[$(date +%T)] slot ${s}: #${idx} ${name} (single job ${jobid}) -> ${log}"
    run_item "${envs}" "${idx}" "${log}"
    rc=$?
    (( rc == 124 )) || stalls=0
    if (( rc == 124 )); then                                 # hung: give it back for another worker
      stalls=$(( stalls + 1 ))
      touch "${DONE}/stall.${idx}.${WORKER}"
      n=$(ls "${DONE}"/stall."${idx}".* 2>/dev/null | wc -l)
      echo "[$(date +%T)] slot ${s}: #${idx} ${name} STALLED (no output for ${STALL_S}s), killed; stall ${n} of this run"
      if (( n >= 2 )); then touch "${DONE}/${idx}.fail_stall"; else rmdir "${CLAIMS}/${idx}" 2>/dev/null; fi
      if (( stalls >= 2 )); then                             # two in a row: this GPU slice is bad
        echo "[$(date +%T)] slot ${s}: two stalls in a row on $(hostname); stopping this worker"
        touch "${DONE}/stop_${WORKER}"; break
      fi
    elif (( rc == 0 )); then
      touch "${DONE}/${idx}.ok"
    elif (( rc == 75 )); then                                # no CUDA on this node: give the run back
      echo "[$(date +%T)] slot ${s}: #${idx} no CUDA on $(hostname); stopping this worker"
      rmdir "${CLAIMS}/${idx}" 2>/dev/null; touch "${DONE}/stop_${WORKER}"; break
    else
      echo "[$(date +%T)] slot ${s}: #${idx} ${name} FAILED rc=${rc} (see ${log})"
      touch "${DONE}/${idx}.fail_rc${rc}"
    fi
  done
}

for s in $(seq 1 "${CONC}"); do slot "${s}" & sleep "${STAGGER_S}"; done
wait
echo "== worker ${WORKER} finished: $(ls "${DONE}" | grep -c '\.ok$') ok, $(ls "${DONE}" | grep -c 'fail_') failed in total =="
