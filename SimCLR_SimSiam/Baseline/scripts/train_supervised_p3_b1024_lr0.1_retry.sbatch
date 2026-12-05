#!/bin/bash
# Retry of the failed 3%-label / batch-1024 supervised baseline.
# All prior settings are preserved; only the base LR is reduced from 0.05 to
# 0.025, yielding peak LR 0.10 under the existing batch-size scaling rule.
# The output directory is new, preserving the failed LR-0.20 artifacts.
#SBATCH --job-name=supervised-p3-b1024-lr0.1
#SBATCH --partition=scavenger-gpu
#SBATCH --gres=gpu:a5000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/work/pl265/HW661_final_project/Baseline/slurm-logs/%x-%j.out
#SBATCH --exclude=dcc-gehmlab-gpu-ferc-s-z25-18,dcc-carlsonlab-gpu-ferc-s-h36-24,dcc-core-gpu-ferc-s-h36-6,dcc-majoroslab-gpu-ferc-a-r32-34

set -euo pipefail

BASELINE_DIR="/hpc/home/pl265/HW661/z_final_project/Baseline"
DATA_DIR="/hpc/home/pl265/HW661/z_final_project/SimCLR/data"
WORK_DIR="/work/pl265/HW661_final_project/Baseline"
PYTHON_BIN="/hpc/group/jilab/pl265/conda_envs/ece661-project4/bin/python"
RUN_NAME="supervised_scratch_p3_b1024_e1000_lr0.1_warmup10"
OUTPUT_DIR="$WORK_DIR/checkpoints/$RUN_NAME"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1

mkdir -p "$OUTPUT_DIR" "$WORK_DIR/slurm-logs"
RESUME_ARGS=()
if [[ -f "$OUTPUT_DIR/latest.pt" && ! -f "$OUTPUT_DIR/final.pt" ]]; then
  echo "Resuming retry from $OUTPUT_DIR/latest.pt"
  RESUME_ARGS+=(--resume)
fi

nvidia-smi
"$PYTHON_BIN" -c "import torch, torchvision; assert torch.cuda.is_available(); print(torch.__version__, torchvision.__version__, torch.cuda.get_device_name(0))"
"$PYTHON_BIN" -u "$BASELINE_DIR/train_labeled.py" \
  --data-dir "$DATA_DIR" \
  --split-manifest "$BASELINE_DIR/splits/cifar10_seed0_nested.json" \
  --label-percent 3 \
  --output-dir "$OUTPUT_DIR" \
  --batch-size 1024 \
  --epochs 1000 \
  --base-learning-rate 0.025 \
  --warmup-epochs 10 \
  --checkpoint-every 10 \
  --log-every 10 \
  --num-workers "$SLURM_CPUS_PER_TASK" \
  --seed 0 \
  "${RESUME_ARGS[@]}"
