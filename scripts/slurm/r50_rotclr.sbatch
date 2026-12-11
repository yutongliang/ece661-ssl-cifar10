#!/bin/bash
# RotCLR (cifar_ssl/pretrain_rotclr.py): the report's SimCLR batch-256 run, imported unchanged
# from SimCLR_SimSiam/SimCLR/pretrain_b9.py, with 3 extra views per image rotated by 90, 180 and
# 270 degrees and counted as positives of the same image. Same arguments as the batch-256 SimCLR
# run: base LR 1.5, temperature 0.5, weight decay 1e-6, 10 warm-up epochs, 1,000 epochs, seed 0.
#   bash scripts/slurm/r50_sbatch.sh scripts/slurm/r50_rotclr.sbatch
# Saves latest.pt every epoch and epoch_NNNN.pt every 100 epochs. Ten minutes before the
# time limit the job requeues itself and resumes from latest.pt.
#SBATCH --job-name=p4-r50-rotclr
#SBATCH --partition=gpu-common,scavenger-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=yl1064@duke.edu
#SBATCH --output=slurm-logs/%x-%j.out
#SBATCH --open-mode=append

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
python_path="${ECE661_PYTHON:-$HOME/miniforge3/envs/ece661-project4/bin/python}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
out=checkpoints/r50/rotclr_b256_lr1.5_seed0
resume=()
[ -f "$out/latest.pt" ] && resume=(--resume)
echo "Node: $(hostname) | restart ${SLURM_RESTART_COUNT:-0} | resume ${resume[*]:-no}"
source scripts/slurm/r50_gpu_check.sh

requeue() { echo "Time limit near: requeueing $SLURM_JOB_ID"; scontrol requeue "$SLURM_JOB_ID"; }
trap requeue USR1
"$python_path" -u -m cifar_ssl.pretrain_rotclr --data-dir data --output-dir "$out" \
  --batch-size 256 --learning-rate 1.5 --temperature 0.5 --weight-decay 1e-6 --warmup-epochs 10 \
  --epochs 1000 --checkpoint-every 100 --rot-views 3 --num-workers 14 --seed 0 "${resume[@]}" &
wait $!
