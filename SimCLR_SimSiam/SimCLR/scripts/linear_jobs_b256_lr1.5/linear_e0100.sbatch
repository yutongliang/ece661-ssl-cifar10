#!/bin/bash
# Linear evaluation of the b256_lr1.5 SimCLR checkpoint after 100 pretraining epochs.
# This file is intentionally not submitted; run: sbatch scripts/linear_jobs_b256_lr1.5/linear_e0100.sbatch
#SBATCH --job-name=linear-b256lr1.5-e0100
#SBATCH --partition=scavenger-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --exclude=dcc-gehmlab-gpu-ferc-s-z25-18,dcc-carlsonlab-gpu-ferc-s-h36-24,dcc-core-gpu-ferc-s-h36-6,dcc-majoroslab-gpu-ferc-a-r32-34

set -euo pipefail
PROJECT_DIR="/hpc/home/pl265/HW661/z_final_project/SimCLR"
PYTHON_BIN="/hpc/group/jilab/pl265/conda_envs/ece661-project4/bin/python"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
cd "$PROJECT_DIR"
mkdir -p slurm-logs results/linear data
"$PYTHON_BIN" -u linear_eval_b9.py --checkpoint checkpoints/b256_lr1.5/epoch_0100.pt --data-dir data --output results/linear/b256_lr1.5_e0100.json --batch-size 512 --epochs 100 --num-workers "$SLURM_CPUS_PER_TASK" --seed 0
