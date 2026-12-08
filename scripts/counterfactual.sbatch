#!/bin/bash
# Counterfactual distributions (scripts/counterfactual.py), one run per array task:
#
#   uv run python -m scripts.counterfactual data/<xx>/<cfg> [--seeds 0-4] --list     # n runs
#   sbatch --array=0-<n-1> scripts/counterfactual.sbatch data/<xx>/<cfg> [--seeds 0-4] [...]
#
# Same arguments (and same --seeds) as for --list: the array task id indexes that list. Resubmitting resumes.
#SBATCH --job-name=cf
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --requeue

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
export TMPDIR=/scratch/$USER/tmp
mkdir -p "$TMPDIR"
export PYTHONUNBUFFERED=1
echo "host=$(hostname) commit=$(git rev-parse HEAD) task=${SLURM_ARRAY_TASK_ID:-none} gpus=${CUDA_VISIBLE_DEVICES:-none}"
uv sync --locked
uv run --locked python -m scripts.counterfactual "$@"
