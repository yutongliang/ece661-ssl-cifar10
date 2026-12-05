#!/bin/bash
# Fine-tune a completed batch-256 SSL encoder on a partial-label CIFAR-10 set.
# Downstream batch size is fixed at 256 to isolate the SSL pretraining source;
# this matches the revised random-initialization batch-256 baselines.
# Usage: sbatch scripts/train_ssl_finetune_b256_revised.sbatch METHOD LABEL_PERCENT
# METHOD is simclr or simsiam; LABEL_PERCENT is 1, 3, 5, or 10.
#SBATCH --job-name=ssl-finetune-b256
#SBATCH --partition=scavenger-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/work/pl265/HW661_final_project/Baseline/slurm-logs/%x-%j.out
#SBATCH --exclude=dcc-gehmlab-gpu-ferc-s-z25-18,dcc-carlsonlab-gpu-ferc-s-h36-24,dcc-core-gpu-ferc-s-h36-6,dcc-majoroslab-gpu-ferc-a-r32-34

set -euo pipefail

if [[ $# -ne 2 || ! "$1" =~ ^(simclr|simsiam)$ || ! "$2" =~ ^(1|3|5|10)$ ]]; then
  echo "Usage: sbatch $0 {simclr|simsiam} {1|3|5|10}" >&2
  exit 2
fi

METHOD="$1"
LABEL_PERCENT="$2"
BASELINE_DIR="/hpc/home/pl265/HW661/z_final_project/Baseline"
DATA_DIR="/hpc/home/pl265/HW661/z_final_project/SimCLR/data"
WORK_DIR="/work/pl265/HW661_final_project/Baseline"
PYTHON_BIN="/hpc/group/jilab/pl265/conda_envs/ece661-project4/bin/python"

case "$METHOD" in
  simclr)
    SOURCE_CHECKPOINT="/hpc/home/pl265/HW661/z_final_project/SimCLR/checkpoints/b256_lr1.5/epoch_1000.pt"
    ;;
  simsiam)
    SOURCE_CHECKPOINT="/work/pl265/HW661_final_project/SimCLR/checkpoints/simsiam_b256_lr0.05/epoch_1000.pt"
    ;;
esac

RUN_NAME="ssl_finetune_${METHOD}_pretrain_b256_p${LABEL_PERCENT}_downstream_b256_e1000_lr0.05_warmup10"
OUTPUT_DIR="$WORK_DIR/checkpoints/$RUN_NAME"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1

if [[ ! -f "$SOURCE_CHECKPOINT" ]]; then
  echo "Missing SSL source checkpoint: $SOURCE_CHECKPOINT" >&2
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
