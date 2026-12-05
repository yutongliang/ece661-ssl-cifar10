#!/bin/bash
# Usage: sbatch scripts/train_supervised.sbatch LABEL_PERCENT BATCH_SIZE
# This launcher trains a ResNet-50 from scratch; it never loads an SSL checkpoint.
#SBATCH --job-name=supervised-cifar
#SBATCH --partition=scavenger-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=/work/pl265/HW661_final_project/Baseline/slurm-logs/%x-%j.out
#SBATCH --exclude=dcc-gehmlab-gpu-ferc-s-z25-18,dcc-carlsonlab-gpu-ferc-s-h36-24,dcc-core-gpu-ferc-s-h36-6,dcc-majoroslab-gpu-ferc-a-r32-34

set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: sbatch $0 LABEL_PERCENT BATCH_SIZE" >&2
  exit 2
fi
LABEL_PERCENT="$1"
BATCH_SIZE="$2"
BASELINE_DIR="/hpc/home/pl265/HW661/z_final_project/Baseline"
DATA_DIR="/hpc/home/pl265/HW661/z_final_project/SimCLR/data"
WORK_DIR="/work/pl265/HW661_final_project/Baseline"
PYTHON_BIN="/hpc/group/jilab/pl265/conda_envs/ece661-project4/bin/python"
RUN_NAME="supervised_scratch_p${LABEL_PERCENT}_b${BATCH_SIZE}"
OUTPUT_DIR="$WORK_DIR/checkpoints/$RUN_NAME"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1

mkdir -p "$OUTPUT_DIR" "$WORK_DIR/slurm-logs"
RESUME_ARGS=()
if [[ -f "$OUTPUT_DIR/latest.pt" && ! -f "$OUTPUT_DIR/final.pt" ]]; then
  RESUME_ARGS+=(--resume)
fi

nvidia-smi
"$PYTHON_BIN" -c "import torch, torchvision; assert torch.cuda.is_available(); print(torch.__version__, torchvision.__version__, torch.cuda.get_device_name(0))"
"$PYTHON_BIN" -u "$BASELINE_DIR/train_labeled.py" \
  --data-dir "$DATA_DIR" \
  --split-manifest "$BASELINE_DIR/splits/cifar10_seed0_nested.json" \
  --label-percent "$LABEL_PERCENT" \
  --output-dir "$OUTPUT_DIR" \
  --batch-size "$BATCH_SIZE" \
  --epochs 200 \
  --checkpoint-every 10 \
  --log-every 10 \
  --num-workers "$SLURM_CPUS_PER_TASK" \
  --seed 0 \
  "${RESUME_ARGS[@]}"
