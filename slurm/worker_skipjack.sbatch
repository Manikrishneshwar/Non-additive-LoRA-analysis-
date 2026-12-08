#!/bin/bash
# The worker (slurm/worker.sbatch) on the class cluster: one 2g.20gb slice job, 4 h cap.
#
# The QoS allows ONE job (pending or running) per user, so workers cannot be chained with
# --dependency, and scrontab is disabled: something must submit the next worker when one ends
# (scripts/skipjack_loop.sh does, or sbatch by hand). The work list has "-" in the queued-job
# column because there is no single-job queue here (scripts/make_worklist.py --plan).
#
# ONE RUN AT A TIME on the 20 GB slice. Measured on the first worker: a vanilla run peaks at
# ~5.7 GB (two fit), but an anchored (si_sd_replay) run peaks at ~13.7 GB, so two anchored runs
# or an anchored run beside a vanilla one die with CUDA OOM (60 of 120 runs did). Merged runs
# write a full model each task: two at once took the 12 GB host-memory request to its limit
# (MaxRSS 12.58 GB) and the worker ended. Use CONC=2 only for a list of vanilla runs.
# New runs stop SAFETY_S before the time limit; how long an anchored run takes on a slice
# alone is not measured yet.
#
#SBATCH --job-name=worker
#SBATCH --partition=interactive_gpu
#SBATCH --gres=gpu:2g.20gb:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3
#SBATCH --mem=6G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=logs/worker-%j.out
export RUNNER="${RUNNER:-slurm/run_skipjack.sbatch}"
export CONC="${CONC:-1}" HOURS="${HOURS:-4}" SAFETY_S="${SAFETY_S:-3600}"
export ENV_ACTIVATE="${ENV_ACTIVATE:-module load python/3.11.9 && source \$HOME/venvs/composecl/bin/activate}"
exec bash slurm/worker.sbatch
