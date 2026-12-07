#!/bin/bash
# RotNet ResNet-50 encoders evaluated with Pengyu's downstream scripts, so RotNet,
# SimCLR and SimSiam share one protocol and the same nested label split.
#   tasks 0-7:  fine-tune (SimCLR_SimSiam/Baseline/train_labeled.py), batch 256, 1,000
#               epochs, base LR 0.05, 10-epoch warm-up + cosine, split cifar10_seed0_nested.json.
#               task = 4*r + f, r = pretraining run (b256, b1024), f = 1, 3, 5, 10%.
#   tasks 8-27: frozen linear eval (SimCLR_SimSiam/SimCLR/linear_eval_b9.py) of every saved
#               encoder: task-8 = 10*r + (epoch/100 - 1).
# Same arguments as Pengyu's launchers (train_ssl_finetune_b256_revised.sbatch, linear_e*.sbatch).
#   bash scripts/slurm/r50_sbatch.sh --array=0-27 scripts/slurm/r50_rotnet_shared_protocol.sbatch
# A requeued fine-tune resumes from latest.pt; a finished task is skipped.
#SBATCH --job-name=p4-r50-rotshared
#SBATCH --partition=gpu-common,scavenger-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
#SBATCH --mail-type=FAIL
#SBATCH --mail-user=yl1064@duke.edu
#SBATCH --output=slurm-logs/%x-%A_%a.out
#SBATCH --open-mode=append
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
python_path="${ECE661_PYTHON:-$HOME/miniforge3/envs/ece661-project4/bin/python}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
source scripts/slurm/r50_gpu_check.sh

runs=(rotnet_r50_b256_lr0p1_seed0 rotnet_r50_b1024_lr0p4_seed0)
pretrain_batch=(256 1024)
task=$SLURM_ARRAY_TASK_ID
ckpt_root=checkpoints/r50/shared_protocol
out_root=results/r50/shared_protocol
root=$PWD
data_dir="$root/data"

convert() {  # convert ENCODER_EPOCH -> path of the converted checkpoint
  local run=$1 epoch=$2
  local src dst
  src=$(printf "checkpoints/r50/%s/encoder_epoch%04d.pt" "$run" "$epoch")
  dst=$(printf "%s/encoders/%s/epoch_%04d.pt" "$ckpt_root" "$run" "$epoch")
  [[ -f "$dst" ]] || "$python_path" scripts/rotnet_to_simclr_format.py "$src" "$dst" --check >&2
  echo "$dst"
}

requeue() { echo "Time limit near: requeueing $SLURM_JOB_ID"; scontrol requeue "$SLURM_JOB_ID"; }
trap requeue USR1

if (( task < 8 )); then
  r=$(( task / 4 )); fractions=(1 3 5 10); pct=${fractions[$(( task % 4 ))]}
  encoder=$(convert "${runs[$r]}" 1000)
  name="ssl_finetune_rotnet_pretrain_b${pretrain_batch[$r]}_p${pct}_downstream_b256_e1000_lr0.05_warmup10"
  out_dir="$ckpt_root/finetune/$name"
  result="$out_root/data_scarcity/$name.json"
  if [[ -f "$result" ]]; then echo "Already complete: $result"; exit 0; fi
  resume=()
  [[ -f "$out_dir/latest.pt" && ! -f "$out_dir/final.pt" ]] && resume=(--resume)
  if [[ ! -f "$out_dir/result.json" ]]; then
    "$python_path" -u SimCLR_SimSiam/Baseline/train_labeled.py \
      --data-dir "$data_dir" \
      --split-manifest SimCLR_SimSiam/Baseline/splits/cifar10_seed0_nested.json \
      --label-percent "$pct" --output-dir "$out_dir" --init-checkpoint "$encoder" \
      --batch-size 256 --epochs 1000 --base-learning-rate 0.05 --warmup-epochs 10 \
      --checkpoint-every 10 --log-every 10 --num-workers "$SLURM_CPUS_PER_TASK" --seed 0 \
      "${resume[@]}" &
    wait $!
  fi
  mkdir -p "$(dirname "$result")"
  cp "$out_dir/result.json" "$result"
  cp "$out_dir/history.jsonl" "${result%.json}.history.jsonl"
  rm -f "$out_dir/final.pt" "$out_dir/latest.pt"   # ~200 MB each; the metrics are kept
elif (( task < 28 )); then
  i=$(( task - 8 )); r=$(( i / 10 )); epoch=$(( (i % 10 + 1) * 100 ))
  encoder=$(convert "${runs[$r]}" "$epoch")
  result=$(printf "%s/linear/rotnet_b%d_e%04d.json" "$out_root" "${pretrain_batch[$r]}" "$epoch")
  if [[ -f "$result" ]]; then echo "Already complete: $result"; exit 0; fi
  # linear_eval_b9.py imports pretrain_b9 from its own folder, so run it from there.
  (cd SimCLR_SimSiam/SimCLR && "$python_path" -u linear_eval_b9.py \
    --checkpoint "$root/$encoder" --data-dir "$data_dir" --output "$root/$result" \
    --batch-size 512 --eval-batch-size 256 --epochs 100 \
    --num-workers "$SLURM_CPUS_PER_TASK" --seed 0) &
  wait $!
else
  echo "Unexpected task $task" >&2; exit 1
fi
