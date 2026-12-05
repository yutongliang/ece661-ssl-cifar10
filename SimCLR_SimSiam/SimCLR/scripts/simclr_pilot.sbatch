#!/bin/bash
# B.9 smoke test.  This is intentionally one small job; it does not create a
# Figure B.7 result.  Submit this before the 15-job sweep.
#SBATCH --job-name=simclr-pilot
#SBATCH --partition=scavenger-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --exclude=dcc-gehmlab-gpu-ferc-s-z25-18,dcc-carlsonlab-gpu-ferc-s-h36-24,dcc-core-gpu-ferc-s-h36-6,dcc-majoroslab-gpu-ferc-a-r32-34

set -euo pipefail
PROJECT_DIR="/hpc/home/pl265/HW661/z_final_project/SimCLR"
PYTHON_BIN="/hpc/group/jilab/pl265/conda_envs/ece661-project4/bin/python"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
cd "$PROJECT_DIR"
mkdir -p slurm-logs checkpoints data
nvidia-smi
"$PYTHON_BIN" -u pretrain_b9.py \
  --data-dir data \
  --output-dir checkpoints/pilot_b256_lr1.0 \
  --batch-size 256 \
  --learning-rate 1.0 \
  --temperature 0.5 \
  --epochs 12 \
  --checkpoint-every 12 \
  --num-workers "$SLURM_CPUS_PER_TASK" \
  --seed 0
