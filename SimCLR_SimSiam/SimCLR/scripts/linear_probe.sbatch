#!/bin/bash
# Frozen linear evaluation for one saved SimCLR encoder checkpoint.
# Usage: sbatch scripts/linear_probe.sbatch CHECKPOINT RESULT_JSON RUN_TAG
# Example: sbatch scripts/linear_probe.sbatch checkpoints/b256_lr1.0/epoch_0100.pt results/linear/b256_lr1.0_e0100.json b256-lr1.0-e0100
#SBATCH --job-name=simclr-linear
#SBATCH --partition=scavenger-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --exclude=dcc-gehmlab-gpu-ferc-s-z25-18,dcc-carlsonlab-gpu-ferc-s-h36-24,dcc-core-gpu-ferc-s-h36-6,dcc-majoroslab-gpu-ferc-a-r32-34

set -euo pipefail
if [[ $# -ne 3 ]]; then
  echo "Usage: sbatch $0 CHECKPOINT RESULT_JSON RUN_TAG" >&2
  exit 2
fi
CHECKPOINT="$1"
RESULT_JSON="$2"
RUN_TAG="$3"
PROJECT_DIR="/hpc/home/pl265/HW661/z_final_project/SimCLR"
PYTHON_BIN="/hpc/group/jilab/pl265/conda_envs/ece661-project4/bin/python"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
cd "$PROJECT_DIR"
mkdir -p slurm-logs results/linear data
nvidia-smi
"$PYTHON_BIN" -u linear_eval_b9.py \
  --checkpoint "$CHECKPOINT" \
  --data-dir data \
  --output "$RESULT_JSON" \
  --batch-size 512 \
  --epochs 100 \
  --num-workers "$SLURM_CPUS_PER_TASK" \
  --seed 0
