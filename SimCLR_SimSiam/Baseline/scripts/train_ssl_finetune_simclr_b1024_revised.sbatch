#!/bin/bash
# Fine-tune the completed SimCLR batch-1024 encoder on a partial-label set.
# The downstream batch remains fixed at 256, matching the revised Stage 2
# protocol and the random-initialization batch-256 baselines.
# Usage: sbatch scripts/train_ssl_finetune_simclr_b1024_revised.sbatch LABEL_PERCENT
# Valid label percentages: 1, 3, 5, or 10.
#SBATCH --job-name=finetune-simclr1024-b256
#SBATCH --partition=scavenger-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/work/pl265/HW661_final_project/Baseline/slurm-logs/%x-%j.out
#SBATCH --exclude=dcc-gehmlab-gpu-ferc-s-z25-18,dcc-carlsonlab-gpu-ferc-s-h36-24,dcc-core-gpu-ferc-s-h36-6,dcc-majoroslab-gpu-ferc-a-r32-34

set -euo pipefail

if [[ $# -ne 1 || ! "$1" =~ ^(1|3|5|10)$ ]]; then
  echo "Usage: sbatch $0 {1|3|5|10}" >&2
  exit 2
fi

LABEL_PERCENT="$1"
BASELINE_DIR="/hpc/home/pl265/HW661/z_final_project/Baseline"
DATA_DIR="/hpc/home/pl265/HW661/z_final_project/SimCLR/data"
WORK_DIR="/work/pl265/HW661_final_project/Baseline"
PYTHON_BIN="/hpc/group/jilab/pl265/conda_envs/ece661-project4/bin/python"
SOURCE_CHECKPOINT="/work/pl265/HW661_final_project/SimCLR/checkpoints/b1024_lr1.5/epoch_1000.pt"
RUN_NAME="ssl_finetune_simclr_pretrain_b1024_p${LABEL_PERCENT}_downstream_b256_e1000_lr0.05_warmup10"
OUTPUT_DIR="$WORK_DIR/checkpoints/$RUN_NAME"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1

if [[ ! -f "$SOURCE_CHECKPOINT" ]]; then
  echo "Missing SimCLR batch-1024 checkpoint: $SOURCE_CHECKPOINT" >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR" "$WORK_DIR/slurm-logs"
RESUME_ARGS=()
if [[ -f "$OUTPUT_DIR/latest.pt" && ! -f "$OUTPUT_DIR/final.pt" ]]; then
  echo "Resuming SSL fine-tuning from $OUTPUT_DIR/latest.pt"
  RESUME_ARGS+=(--resume)
fi

nvidia-smi
"$PYTHON_BIN" -c "import torch, torchvision; assert torch.cuda.is_available(); print(torch.__version__, torchvision.__version__, torch.cuda.get_device_name(0))"
"$PYTHON_BIN" -u "$BASELINE_DIR/train_labeled.py" \
  --data-dir "$DATA_DIR" \
  --split-manifest "$BASELINE_DIR/splits/cifar10_seed0_nested.json" \
  --label-percent "$LABEL_PERCENT" \
  --output-dir "$OUTPUT_DIR" \
  --init-checkpoint "$SOURCE_CHECKPOINT" \
  --batch-size 256 \
  --epochs 1000 \
  --base-learning-rate 0.05 \
  --warmup-epochs 10 \
  --checkpoint-every 10 \
  --log-every 10 \
  --num-workers "$SLURM_CPUS_PER_TASK" \
  --seed 0 \
  "${RESUME_ARGS[@]}"
