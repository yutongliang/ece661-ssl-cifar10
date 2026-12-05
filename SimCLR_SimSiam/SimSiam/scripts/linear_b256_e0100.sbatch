#!/bin/bash
# Frozen linear probe for SimSiam-256 checkpoint at pretraining epoch 100.
# Trains only a zero-initialized 10-class head on full CIFAR-10 training data.
#SBATCH --job-name=simsiam-lin256-e0100
#SBATCH --partition=scavenger-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/work/pl265/HW661_final_project/SimCLR/slurm-logs/%x-%j.out
#SBATCH --exclude=dcc-gehmlab-gpu-ferc-s-z25-18,dcc-carlsonlab-gpu-ferc-s-h36-24,dcc-core-gpu-ferc-s-h36-6,dcc-majoroslab-gpu-ferc-a-r32-34
set -euo pipefail
exec /usr/bin/bash /hpc/home/pl265/HW661/z_final_project/SimSiam/scripts/run_linear_probe_b256.sh 100
