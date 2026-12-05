#!/bin/bash
# Submit the ten frozen linear evaluations for SimCLR batch-1024 checkpoints.

set -euo pipefail

SCRIPT_DIR="/hpc/home/pl265/HW661/z_final_project/SimCLR/scripts"
for epoch in 100 200 300 400 500 600 700 800 900 1000; do
  epoch_tag=$(printf '%04d' "$epoch")
  /usr/bin/sbatch \
    --job-name="simclr-lin1024-e${epoch_tag}" \
    "$SCRIPT_DIR/linear_b1024.sbatch" "$epoch"
done
