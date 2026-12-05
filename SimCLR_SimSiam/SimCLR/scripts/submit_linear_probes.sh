#!/bin/bash
# Submit one independent frozen linear-probe job for every available B.7
# checkpoint.  Run only after reviewing pretraining jobs.  Missing checkpoints
# are skipped, so it is safe to use while a partial sweep exists.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p slurm-logs results/linear
shopt -s nullglob

count=0
for checkpoint in checkpoints/b*_lr*/epoch_*.pt; do
  run_dir="$(basename "$(dirname "$checkpoint")")"
  epoch="$(basename "$checkpoint" .pt | sed 's/epoch_//')"
  result="results/linear/${run_dir}_e${epoch}.json"
  if [[ -e "$result" ]]; then
    echo "Already evaluated: $result"
    continue
  fi
  tag="${run_dir}-e${epoch}"
  echo "Submitting linear probe ${tag}"
  sbatch --job-name="linear-${tag}" scripts/linear_probe.sbatch "$checkpoint" "$result" "$tag"
  ((count+=1))
done
echo "Submitted ${count} independent linear-probe jobs."
