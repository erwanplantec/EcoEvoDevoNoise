#!/bin/bash
# Generic SLURM script: each array task is one (sweep combo, seed) run of the config given as argument.
# Do not write one per config; submit with
#
#   uv run python -m scripts.submit configs/<xx>/<cfg>.yml [--seeds 0-4] [--time=01:00:00] ...
#
# Array task id -> combo = id % n_combos, seed = id // n_combos (no sweep: seed = id).
# Resubmitting (or a requeue) resumes from the latest checkpoint and skips finished runs.
# Any #SBATCH option below can be overridden through scripts/submit.py.
# logs/ must exist before submitting (SLURM opens the --output files before the script runs);
# it is kept in git via logs/.gitkeep.
#SBATCH --job-name=ednn
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --mail-type=END
#SBATCH --mail-user=slack

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"

export TMPDIR=/scratch/$USER/tmp
mkdir -p "$TMPDIR"
export PYTHONUNBUFFERED=1   # stream prints to the log files instead of buffering them

echo "host=$(hostname) dir=$(pwd) commit=$(git rev-parse HEAD) task=${SLURM_ARRAY_TASK_ID:-none} gpus=${CUDA_VISIBLE_DEVICES:-none}"

uv sync --locked

if [[ -z "${EDNN_PER_GPU:-}" ]]; then
    uv run --locked python -m scripts.run_experiment "$@"
    exit
fi

# Several runs sharing this GPU (submit --per-gpu K): array index j runs the task ids
# EDNN_TASK_IDS[j*K .. j*K+K-1] (":"-separated) in parallel, each with its own log file. XLA must
# not preallocate most of the GPU memory, or the second process cannot start.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
IFS=':' read -r -a ALL_IDS <<< "$EDNN_TASK_IDS"
start=$(( SLURM_ARRAY_TASK_ID * EDNN_PER_GPU ))
pids=()
for (( i = start; i < start + EDNN_PER_GPU && i < ${#ALL_IDS[@]}; i++ )); do
    tid=${ALL_IDS[$i]}
    log="logs/${SLURM_JOB_NAME}_${SLURM_ARRAY_JOB_ID}_task${tid}"
    echo "task id $tid -> $log.out"
    uv run --locked python -m scripts.run_experiment "$@" --task-id "$tid" > "$log.out" 2> "$log.err" &
    pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit $status
