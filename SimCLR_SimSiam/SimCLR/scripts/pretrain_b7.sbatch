#!/bin/bash
# One independent Figure B.7-style SimCLR pretraining configuration.
# Usage: sbatch scripts/pretrain_b7.sbatch BATCH_SIZE BASE_LR RUN_NAME
# Example: sbatch scripts/pretrain_b7.sbatch 512 1.0 b512_lr1.0
#
# BATCH_SIZE and BASE_LR change SimCLR pretraining, not the linear classifier.
# The sweep submitter provides a batch-size-appropriate GPU type and wall time.
#SBATCH --job-name=simclr-b7
#SBATCH --partition=scavenger-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=16:00:00
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --exclude=dcc-gehmlab-gpu-ferc-s-z25-18,dcc-carlsonlab-gpu-ferc-s-h36-24,dcc-core-gpu-ferc-s-h36-6,dcc-majoroslab-gpu-ferc-a-r32-34

set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "Usage: sbatch $0 BATCH_SIZE BASE_LR RUN_NAME" >&2
  exit 2
fi
BATCH_SIZE="$1"
BASE_LR="$2"
RUN_NAME="$3"

PROJECT_DIR="/hpc/home/pl265/HW661/z_final_project/SimCLR"
PYTHON_BIN="/hpc/group/jilab/pl265/conda_envs/ece661-project4/bin/python"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
cd "$PROJECT_DIR"

mkdir -p slurm-logs checkpoints results data
RESUME_ARGS=()
if [[ -f "checkpoints/${RUN_NAME}/latest.pt" ]]; then
  echo "Resuming ${RUN_NAME} from checkpoints/${RUN_NAME}/latest.pt"
  RESUME_ARGS+=(--resume)
fi
nvidia-smi
"$PYTHON_BIN" -c "import torch, torchvision; assert torch.cuda.is_available(); print(torch.__version__, torchvision.__version__, torch.cuda.get_device_name(0))"

"$PYTHON_BIN" -u pretrain_b9.py \
  --data-dir data \
  --output-dir "checkpoints/${RUN_NAME}" \
  --batch-size "$BATCH_SIZE" \
  --learning-rate "$BASE_LR" \
  --temperature 0.5 \
  --epochs 1000 \
  --checkpoint-every 100 \
  --num-workers "$SLURM_CPUS_PER_TASK" \
  --seed 0 \
  "${RESUME_ARGS[@]}"
