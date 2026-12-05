#!/bin/bash
# Shared body for the ten SimCLR-1024 frozen-linear-evaluation jobs.
# The supplied epoch selects the SSL checkpoint; evaluation trains only a
# fresh zero-initialized 10-class head on full CIFAR-10 training data.

set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 PRETRAINING_EPOCH" >&2
  exit 2
fi

EPOCH="$1"
case "$EPOCH" in
  100|200|300|400|500|600|700|800|900|1000) ;;
  *)
    echo "PRETRAINING_EPOCH must be one of 100, 200, ..., 1000" >&2
    exit 2
    ;;
esac

SIMCLR_DIR="/hpc/home/pl265/HW661/z_final_project/SimCLR"
WORK_DIR="/work/pl265/HW661_final_project/SimCLR"
PYTHON_BIN="/hpc/group/jilab/pl265/conda_envs/ece661-project4/bin/python"
EPOCH_TAG=$(printf '%04d' "$EPOCH")
CHECKPOINT="$WORK_DIR/checkpoints/b1024_lr1.5/epoch_${EPOCH_TAG}.pt"
OUTPUT="$WORK_DIR/results/linear/simclr_b1024_lr1.5_e${EPOCH_TAG}.json"

export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1

if [[ ! -f "$CHECKPOINT" ]]; then
  echo "Missing SimCLR checkpoint: $CHECKPOINT" >&2
  exit 1
fi
if [[ -e "$OUTPUT" ]]; then
  echo "Refusing to overwrite an existing result: $OUTPUT" >&2
  exit 1
fi

mkdir -p "$WORK_DIR/results/linear" "$WORK_DIR/slurm-logs"
nvidia-smi
"$PYTHON_BIN" -c "import torch, torchvision; assert torch.cuda.is_available(); print(torch.__version__, torchvision.__version__, torch.cuda.get_device_name(0))"

"$PYTHON_BIN" -u "$SIMCLR_DIR/linear_eval_b9.py" \
  --checkpoint "$CHECKPOINT" \
  --data-dir "$SIMCLR_DIR/data" \
  --output "$OUTPUT" \
  --batch-size 512 \
  --eval-batch-size 256 \
  --epochs 100 \
  --num-workers "$SLURM_CPUS_PER_TASK" \
  --seed 0
