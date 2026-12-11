#!/bin/bash
# RotCLR encoders under the report's shared downstream protocol: the same scripts and
# arguments as r50_rotnet_shared_protocol.sbatch, so every method is evaluated identically.
#   tasks 0-3:  fine-tune all layers from the epoch-1,000 encoder with 1, 3, 5, 10% labels.
#   tasks 4-13: frozen linear evaluation of epoch 100 * (task - 3).
# Results go to results/r50/rotclr/. The shared linear script reports the method by checkpoint
# format and so prints "simclr" for RotCLR; the file name and checkpoint path identify it.
# Four workers, as in the SimCLR evaluations: the worker count changes the augmentation stream.
#   bash scripts/slurm/r50_sbatch.sh --array=0-13 --dependency=afterok:PRETRAIN_JOB \
#       scripts/slurm/r50_rotclr_eval.sbatch
# Finished tasks are skipped. Unlike the RotNet job, final.pt is kept for the failure analysis.
#SBATCH --job-name=p4-r50-rotclreval
#SBATCH --partition=gpu-common,scavenger-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
#SBATCH --output=slurm-logs/%x-%A_%a.out
#SBATCH --open-mode=append
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
python_path="${ECE661_PYTHON:-$HOME/miniforge3/envs/ece661-project4/bin/python}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
root=$PWD
task=$SLURM_ARRAY_TASK_ID
run=checkpoints/r50/rotclr_b256_lr1.5_seed0
out_root=results/r50/rotclr
(( task <= 13 )) || { echo "Unexpected task $task" >&2; exit 1; }

if (( task < 4 )); then epoch=1000; else epoch=$(( (task - 3) * 100 )); fi
encoder=$(printf "%s/epoch_%04d.pt" "$run" "$epoch")
[[ -f "$encoder" ]] || { echo "Not saved yet: $encoder" >&2; exit 1; }
source scripts/slurm/r50_gpu_check.sh

requeue() { echo "Time limit near: requeueing $SLURM_JOB_ID"; scontrol requeue "$SLURM_JOB_ID"; }
trap requeue USR1

if (( task < 4 )); then
  fractions=(1 3 5 10); pct=${fractions[$task]}
  name="ssl_finetune_rotclr_pretrain_b256_p${pct}_downstream_b256_e1000_lr0.05_warmup10"
  out_dir="checkpoints/r50/rotclr_finetune/$name"
  result="$out_root/data_scarcity/$name.json"
  if [[ -f "$result" ]]; then echo "Already complete: $result"; exit 0; fi
  resume=()
  [[ -f "$out_dir/latest.pt" && ! -f "$out_dir/final.pt" ]] && resume=(--resume)
  if [[ ! -f "$out_dir/result.json" ]]; then
    "$python_path" -u SimCLR_SimSiam/Baseline/train_labeled.py \
      --data-dir "$root/data" \
      --split-manifest SimCLR_SimSiam/Baseline/splits/cifar10_seed0_nested.json \
      --label-percent "$pct" --output-dir "$out_dir" --init-checkpoint "$encoder" \
      --batch-size 256 --epochs 1000 --base-learning-rate 0.05 --warmup-epochs 10 \
      --checkpoint-every 10 --log-every 10 --num-workers 4 --seed 0 \
      "${resume[@]}" &
    wait $!
  fi
  mkdir -p "$(dirname "$result")"
  cp "$out_dir/history.jsonl" "${result%.json}.history.jsonl"
  cp "$out_dir/result.json" "$result"
else
  result=$(printf "%s/linear/rotclr_b256_e%04d.json" "$out_root" "$epoch")
  if [[ -f "$result" ]]; then echo "Already complete: $result"; exit 0; fi
  # linear_eval_b9.py imports pretrain_b9 from its own folder, so run it from there.
  (cd SimCLR_SimSiam/SimCLR && "$python_path" -u linear_eval_b9.py \
    --checkpoint "$root/$encoder" --data-dir "$root/data" --output "$root/$result" \
    --batch-size 512 --eval-batch-size 256 --epochs 100 \
    --num-workers 4 --seed 0) &
  wait $!
fi
