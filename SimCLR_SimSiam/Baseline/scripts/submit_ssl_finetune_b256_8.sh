#!/bin/bash
# Submit the eight fixed-downstream-batch-256 Stage 2 jobs for the completed
# SimCLR-256 and SimSiam-256 source encoders. This script is not run
# automatically; use it only after explicitly deciding to submit the jobs.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
for method in simclr simsiam; do
  for label_percent in 1 3 5 10; do
    job_name="finetune-${method}256-p${label_percent}-b256"
    sbatch --job-name="$job_name" "$SCRIPT_DIR/train_ssl_finetune_b256_revised.sbatch" \
      "$method" "$label_percent"
  done
done
