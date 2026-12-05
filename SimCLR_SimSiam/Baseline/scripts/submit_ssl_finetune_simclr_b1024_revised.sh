#!/bin/bash
# Submit all four label fractions for the SimCLR batch-1024 Stage 2 source.

set -euo pipefail

SCRIPT="/hpc/home/pl265/HW661/z_final_project/Baseline/scripts/train_ssl_finetune_simclr_b1024_revised.sbatch"
for label_percent in 1 3 5 10; do
  /usr/bin/sbatch \
    --job-name="finetune-simclr1024-p${label_percent}-b256" \
    "$SCRIPT" "$label_percent"
done
