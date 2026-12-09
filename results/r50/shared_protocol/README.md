# RotNet under the shared downstream protocol

RotNet ResNet-50 encoders evaluated with Pengyu's downstream scripts and his nested label
split, the same protocol as the SimCLR, SimSiam and supervised rows in `../pengyu/`
(job 63398095, `scripts/slurm/r50_rotnet_shared_protocol.sbatch`).

- `data_scarcity/`: whole-network fine-tunes of the epoch-1000 encoders, batch 256, 1,000
  epochs, base LR 0.05, 10-epoch warm-up + cosine. `*.history.jsonl` has per-epoch loss and
  training accuracy.
- `linear/`: frozen linear evaluation of every saved encoder, batch 512, LR 0.2, cosine,
  100 epochs, resized-crop + flip augmentation.
- `finetune.csv`, `linear.csv`: the same numbers in the schema of `../pengyu/`, built from
  the JSON files. `batch_size` is the RotNet pretraining batch.

The RotNet-pipeline results (plateau schedule, fine-tuning at the pretraining batch, own
label subsets) remain in `../finetune.csv` and `../linear.csv`.
