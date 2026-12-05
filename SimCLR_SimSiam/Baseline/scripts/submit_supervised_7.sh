#!/bin/bash
# Submit the seven valid supervised-from-scratch configurations.
# 1% has only 500 labeled images, so batch 1024 is intentionally omitted.
set -euo pipefail

cd "$(dirname "$0")/.."
for label_percent in 1 3 5 10; do
  if [[ "$label_percent" == "1" ]]; then
    batch_sizes=(256)
  else
    batch_sizes=(256 1024)
  fi
  for batch_size in "${batch_sizes[@]}"; do
    run_name="supervised_scratch_p${label_percent}_b${batch_size}"
    result_path="/work/pl265/HW661_final_project/Baseline/checkpoints/${run_name}/result.json"
    if [[ -f "$result_path" ]]; then
      echo "Already complete: $run_name"
      continue
    fi
    if squeue -h -u "$USER" -o "%j" | grep -Fxq "$run_name"; then
      echo "Already queued or running: $run_name"
      continue
    fi
    if [[ "$batch_size" == "1024" ]]; then
      gpu_args=(--gres=gpu:a5000:1)
    else
      gpu_args=(--gres=gpu:1)
    fi
    sbatch "${gpu_args[@]}" --job-name="$run_name" scripts/train_supervised.sbatch "$label_percent" "$batch_size"
  done
done
