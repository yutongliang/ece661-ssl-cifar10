#!/bin/bash
# Frozen linear probe for one SimCLR batch-1024 checkpoint.
# Usage: sbatch --job-name=simclr-lin1024-e0100 linear_b1024.sbatch 100
#SBATCH --job-name=simclr-lin1024
#SBATCH --partition=scavenger-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=/work/pl265/HW661_final_project/SimCLR/slurm-logs/%x-%j.out
#SBATCH --exclude=dcc-gehmlab-gpu-ferc-s-z25-18,dcc-carlsonlab-gpu-ferc-s-h36-24,dcc-core-gpu-ferc-s-h36-6,dcc-majoroslab-gpu-ferc-a-r32-34

set -euo pipefail
exec /usr/bin/bash /hpc/home/pl265/HW661/z_final_project/SimCLR/scripts/run_linear_probe_b1024.sh "$1"
