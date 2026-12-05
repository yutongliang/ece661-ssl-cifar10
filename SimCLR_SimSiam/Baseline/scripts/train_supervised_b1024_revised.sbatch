#!/bin/bash
# Revised batch-1024 supervised baseline.  This is deliberately separate from
# the completed 200-epoch/no-warm-up artifacts: it starts from seed 0, warms
# LR 0.20 for ten epochs, then cosine-decays through epoch 1000.
# Usage: sbatch scripts/train_supervised_b1024_revised.sbatch LABEL_PERCENT
# Valid label percentages: 3, 5, or 10.  The 1% / 1024 condition remains N/A.
#SBATCH --job-name=supervised-b1024-revised
#SBATCH --partition=scavenger-gpu
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/work/pl265/HW661_final_project/Baseline/slurm-logs/%x-%j.out
#SBATCH --exclude=dcc-gehmlab-gpu-ferc-s-z25-18,dcc-carlsonlab-gpu-ferc-s-h36-24,dcc-core-gpu-ferc-s-h36-6,dcc-majoroslab-gpu-ferc-a-r32-34

set -euo pipefail

if [[ $# -ne 1 || ! "$1" =~ ^(3|5|10)$ ]]; then
  echo "Usage: sbatch $0 LABEL_PERCENT   # LABEL_PERCENT is 3, 5, or 10" >&2
  exit 2
fi

LABEL_PERCENT="$1"
BASELINE_DIR="/hpc/home/pl265/HW661/z_final_project/Baseline"
DATA_DIR="/hpc/home/pl265/HW661/z_final_project/SimCLR/data"
WORK_DIR="/work/pl265/HW661_final_project/Baseline"
PYTHON_BIN="/hpc/group/jilab/pl265/conda_envs/ece661-project4/bin/python"
RUN_NAME="supervised_scratch_p${LABEL_PERCENT}_b1024_e1000_lr0.2_warmup10"
OUTPUT_DIR="$WORK_DIR/checkpoints/$RUN_NAME"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1

mkdir -p "$OUTPUT_DIR" "$WORK_DIR/slurm-logs"
RESUME_ARGS=()
if [[ -f "$OUTPUT_DIR/latest.pt" && ! -f "$OUTPUT_DIR/final.pt" ]]; then
  echo "Resuming revised batch-1024 baseline from $OUTPUT_DIR/latest.pt"
  RESUME_ARGS+=(--resume)
fi

nvidia-smi
"$PYTHON_BIN" -c "import torch, torchvision; assert torch.cuda.is_available(); print(torch.__version__, torchvision.__version__, torch.cuda.get_device_name(0))"
"$PYTHON_BIN" -u "$BASELINE_DIR/train_labeled.py" \
  --data-dir "$DATA_DIR" \
  --split-manifest "$BASELINE_DIR/splits/cifar10_seed0_nested.json" \
  --label-percent "$LABEL_PERCENT" \
  --output-dir "$OUTPUT_DIR" \
  --batch-size 1024 \
  --epochs 1000 \
  --base-learning-rate 0.05 \
  --warmup-epochs 10 \
  --checkpoint-every 10 \
  --log-every 10 \
  --num-workers "$SLURM_CPUS_PER_TASK" \
  --seed 0 \
  "${RESUME_ARGS[@]}"
