#!/bin/bash
# SimSiam CIFAR-10 pretraining: global batch 1024, official optimizer defaults.
# Two DDP ranks each process 512 examples on a separate A5000.  DDP averages
# the two local gradients, while SyncBatchNorm uses the global batch statistics.
# The data pipeline is the same B.9 two-view CIFAR pipeline as the SimCLR runs.
#SBATCH --job-name=simsiam-b1024-ddp
#SBATCH --partition=scavenger-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a5000:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=16:00:00
#SBATCH --output=/work/pl265/HW661_final_project/SimCLR/slurm-logs/%x-%j.out
#SBATCH --exclude=dcc-gehmlab-gpu-ferc-s-z25-18,dcc-carlsonlab-gpu-ferc-s-h36-24,dcc-core-gpu-ferc-s-h36-6,dcc-majoroslab-gpu-ferc-a-r32-34

set -euo pipefail

PROJECT_DIR="/hpc/home/pl265/HW661/z_final_project/SimSiam"
SIMCLR_DIR="/hpc/home/pl265/HW661/z_final_project/SimCLR"
WORK_DIR="/work/pl265/HW661_final_project/SimCLR"
PYTHON_BIN="/hpc/group/jilab/pl265/conda_envs/ece661-project4/bin/python"
OUTPUT_DIR="$WORK_DIR/checkpoints/simsiam_b1024_lr0.05"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
WORKERS_PER_RANK=$((SLURM_CPUS_PER_TASK / 2))

mkdir -p "$OUTPUT_DIR" "$WORK_DIR/results/linear" "$WORK_DIR/slurm-logs"
RESUME_ARGS=()
if [[ -f "$OUTPUT_DIR/latest.pt" ]]; then
  echo "Resuming SimSiam batch-1024 run from $OUTPUT_DIR/latest.pt"
  RESUME_ARGS+=(--resume)
fi

nvidia-smi
"$PYTHON_BIN" -c "import torch, torchvision; assert torch.cuda.is_available(); print(torch.__version__, torchvision.__version__, torch.cuda.get_device_name(0))"

"$PYTHON_BIN" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 "$PROJECT_DIR/pretrain_simsiam.py" \
  --data-dir "$SIMCLR_DIR/data" \
  --output-dir "$OUTPUT_DIR" \
  --batch-size 1024 \
  --epochs 1000 \
  --checkpoint-every 100 \
  --num-workers "$WORKERS_PER_RANK" \
  --seed 0 \
  "${RESUME_ARGS[@]}"
