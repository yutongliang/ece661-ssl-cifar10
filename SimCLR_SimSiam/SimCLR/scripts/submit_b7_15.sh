#!/bin/bash
# Submit independent SimCLR pretraining jobs (not a job array).
# Each job runs one batch size / base learning-rate pair to 1,000 epochs.
#
# GPU requests are selected by batch size, rather than by generic `gpu:1`:
#   256       -> any GPU; 16 h (a 2080 Ti took about 14.5 h for 1,000 epochs)
#   512,1024  -> RTX A5000 (24 GB); 12 h
#   2048      -> RTX A6000 (48 GB); 12 h
#   4096      -> RTX A6000 (48 GB); 16 h for the larger NT-Xent matrix
#
# Completed and already queued/running jobs are skipped.  A partial job with a
# latest.pt but no active Slurm job is submitted again and resumes automatically.
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p slurm-logs checkpoints results data

for batch_size in 256 512 1024 2048 4096; do
  case "$batch_size" in
    256)
      gpu_args=(--gres=gpu:1)
      wall_time=16:00:00
      ;;
    512|1024)
      gpu_args=(--gres=gpu:a5000:1)
      wall_time=12:00:00
      ;;
    2048)
      gpu_args=(--gres=gpu:a6000:1)
      wall_time=12:00:00
      ;;
    4096)
      gpu_args=(--gres=gpu:a6000:1)
      wall_time=16:00:00
      ;;
  esac

  for learning_rate in 0.5 1.0 1.5; do
    run_name="b${batch_size}_lr${learning_rate}"
    if [[ -f "checkpoints/${run_name}/epoch_1000.pt" ]]; then
      echo "Already complete: ${run_name}"
      continue
    fi
    if squeue -h -u "$USER" -o "%j" | grep -Fxq "simclr-${run_name}" \
      || squeue -h -u "$USER" -o "%j" | grep -Fxq "simclr-${run_name}-resume"; then
      echo "Already queued or running: ${run_name}"
      continue
    fi
    echo "Submitting ${run_name} (${gpu_args[*]}, ${wall_time})"
    sbatch "${gpu_args[@]}" --time="$wall_time" --job-name="simclr-${run_name}" \
      scripts/pretrain_b7.sbatch "$batch_size" "$learning_rate" "$run_name"
  done
done
