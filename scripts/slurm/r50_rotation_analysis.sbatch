#!/bin/bash
# Frozen-feature rotation analysis (scripts/rotation_analysis.py). All arguments are passed on:
#   bash scripts/slurm/r50_sbatch.sh scripts/slurm/r50_rotation_analysis.sbatch \
#       --out-dir results/r50/rotation [--recalibrate-bn] NAME=CHECKPOINT ...
# Finished checkpoints are skipped, so a requeued job continues where it stopped.
#SBATCH --job-name=p4-r50-rotan
#SBATCH --partition=gpu-common,scavenger-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=3:00:00
#SBATCH --requeue
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --open-mode=append

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
python_path="${ECE661_PYTHON:-$HOME/miniforge3/envs/ece661-project4/bin/python}"
export PYTHONNOUSERSITE=1
echo "Node: $(hostname) | restart ${SLURM_RESTART_COUNT:-0}"
source scripts/slurm/r50_gpu_check.sh
"$python_path" -u scripts/rotation_analysis.py "$@"
