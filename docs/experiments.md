# Experiments

All methods use CIFAR-10 (50,000 training and 10,000 test images). Pretraining
uses the training images without class labels; downstream results are CIFAR-10
test top-1 from one run with seed 0. [Proposal and references](references/README.md)

## ResNet-50 comparison

Every method shares the ResNet-50 that SimCLR Appendix B.9 uses for CIFAR-10. All
97 runs are finished, and the [report](report/main.pdf) uses these numbers.

### Results

| Method | Batch | 1% | 3% | 5% | 10% | 100% (linear only) |
|---|---:|---:|---:|---:|---:|---:|
| Supervised (scratch) | 256 | 31.4 | 42.3 | 55.1 | 72.0 | – |
| Supervised (scratch) | 1024 | –¹ | 38.4 | 50.1 | 60.9 | – |
| RotNet | 256 | 36.5 | 69.5 | 73.8 | 82.5 | 20.5² |
| RotNet | 1024 | 36.8 | 68.3 | 73.8 | 82.0 | 21.3² |
| SimSiam | 256 | 59.1 | 73.1 | 78.1 | 83.9 | 85.8 |
| SimSiam | 1024 | 58.3 | 71.8 | 78.5 | 84.2 | 88.1 |
| SimCLR | 256 | **89.1** | **90.3** | **90.6** | **91.2** | **92.7** |
| SimCLR | 1024 | **89.9** | **91.0** | **91.4** | **92.3** | **93.1** |

- **1%–10%:** the whole network is fine-tuned from the epoch-1,000 encoder, always at
  batch 256. The batch column is the *pretraining* batch for RotNet, SimSiam and SimCLR,
  and the *training* batch for the supervised rows.
- **100% (linear only):** a linear classifier on the frozen epoch-1,000 encoder.
- ¹ The 500-image subset is smaller than one batch of 1024, so this run does not exist.
- ² The shared probe barely fits RotNet's features. A converged probe on the same features
  reaches 81.9% and 81.4% ([explanation](RotNet.md#ablation--why-does-linear-accuracy-fall-late-in-pretraining)).

Sources: [RotNet](../results/r50/shared_protocol/) ·
[SimCLR, SimSiam and supervised](../results/r50/pengyu/). Linear evaluation at every
checkpoint is in the [supplement](report/supplement.pdf).

### Runs

| Group | Runs | Owner |
|---|---:|---|
| Pretraining: 3 methods × 2 batch sizes, 1,000 epochs, encoder saved every 100 | 6 | RotNet: Teresa. SimCLR and SimSiam: Pengyu |
| Linear evaluation: 6 pretraining runs × 10 checkpoints | 60 | Same |
| Fine-tuning: 6 epoch-1,000 encoders × 4 label fractions | 24 | Same |
| Supervised baseline: 1, 3, 5, 10% at batch 256; 3, 5, 10% at batch 1024 | 7 | Pengyu |
| **Total** | **97** | |

A supervised ResNet-50 on 100% of the labels was planned but not run, so the report cites
the SimCLR paper's 95.1%.

### Pretraining recipes

| | RotNet | SimCLR | SimSiam |
|---|---|---|---|
| Views per image | 4 rotations | 2 augmented | 2 augmented |
| Head | Linear, 4-way | MLP 2048 → 2048 → 128 | 3-layer projector, 2-layer predictor |
| Optimizer | SGD, momentum 0.9 | LARS, momentum 0.9 | SGD, momentum 0.9 |
| Peak LR (B = batch) | 0.1 × B / 256 | 1.5 × B / 256 | 0.05 × B / 256 |
| Weight decay | 5e-4 | 1e-6 | 1e-4 |
| Schedule | 10-epoch warm-up, cosine | 10-epoch warm-up, cosine | Cosine |
| Augmentation | Crop and flip | Resized crop, flip, color jitter, grayscale | Same as SimCLR |

The encoder has the B.9 CIFAR stem (3×3 stride-1 first conv, no max-pool) and a 2048-d
feature. SimCLR uses temperature 0.5. RotNet at batch 1024 accumulates 4 sub-batches of 256
images, so batch norm sees the same number of images at both batch sizes.

### Downstream recipe

Every number in the results table uses this recipe, implemented in Pengyu's
[train_labeled.py](../SimCLR_SimSiam/Baseline/train_labeled.py) and
[linear_eval_b9.py](../SimCLR_SimSiam/SimCLR/linear_eval_b9.py).

| | Fine-tuning (1, 3, 5, 10%) | Linear evaluation (100%) |
|---|---|---|
| What trains | Encoder plus a new Linear(2048→10) | Linear(2048→10) only |
| Starting point | Epoch-1,000 encoder | Every saved encoder |
| Batch | 256 | 512 |
| LR | 0.05, 10-epoch warm-up, cosine | 0.2, cosine |
| Epochs | 1,000 | 100 |
| Optimizer | SGD, Nesterov momentum 0.9, no weight decay | Same |
| Augmentation | Resized crop and flip | Same |
| Labels | [Nested class-balanced split](../SimCLR_SimSiam/Baseline/splits/cifar10_seed0_nested.json) | All 50,000 |

The supervised baseline uses the fine-tuning recipe from random weights. At batch 1024 its
LR is 0.2, except 0.1 for the 3% run. Test accuracy is measured on the final model and never
used for stopping or selection.

RotNet was first evaluated with an earlier pipeline (plateau schedule, at most 100 epochs,
fine-tuning at the pretraining batch). Its fine-tuning results are superseded. Its linear
probe is still used as a second RotNet probe, as [RotNet.md](RotNet.md#earlier-evaluation-pipeline)
explains.

## RotCLR follow-up

15 runs outside the 97 above, added 2026-12-09: [method, results and analysis](RotCLR.md)

| Stage | Runs | Status |
|---|---:|---|
| Pretraining, batch 256, 1,000 epochs | 1 | Done |
| Linear evaluation, every 100 epochs | 10 | Done |
| Fine-tuning at 1, 3, 5, 10% labels | 4 | Done |

## ResNet-20 study · RotNet only

Before the team moved to ResNet-50, Teresa ran RotNet and a supervised baseline on
ResNet-20. The study is complete ([results](../results/rotnet/README.md)) and is in the
report's supplement. SimCLR and SimSiam were not run on ResNet-20, so the
[SimCLR grid](../experiments/simclr/) was never used.

### Part 1 · Batch size and pretraining duration

A **frozen probe** keeps the encoder fixed and trains a fresh linear classifier
on its features. It measures how easily those features separate the ten classes.

| Setting | RotNet |
|---|---|
| Batch sizes in original images | 256, 512, 1024, 2048, 4096 |
| Pretraining learning rates | 0.03, 0.1, 0.3 with no batch scaling |
| Views per image | Four rotations |
| Schedule and snapshots | 1,000 epochs, save every 100 |
| Grid and probe inputs | [Runs](../experiments/rotnet/sweep.csv) · [Probes](../experiments/rotnet/milestones.json) |
| Designated encoder, chosen in advance | Batch 1024, LR 0.1, epoch 1,000 |

Each short-duration point is a snapshot of a 1,000-epoch schedule. The figure shows the mean
and sample standard deviation of accuracy **across the three learning rates**, all with seed 0.

### Part 2 · Label efficiency

Each label fraction has a fine-tune from the designated encoder, a supervised baseline on
the same subset, and a frozen probe. 8% (4,000 labels) is the common CIFAR-10
semi-supervised setting.

| Label fraction | Labeled images | Images per class | Classifier updates per epoch |
|---:|---:|---:|---:|
| 1% | 500 | 50 | 39 |
| 5% | 2,500 | 250 | 39 |
| 8% | 4,000 | 400 | 39 |
| 10% | 5,000 | 500 | 39 |
| 20% | 10,000 | 1,000 | 78 |
| 100% | 50,000 | 5,000 | 390 |

Use the [saved seed-0 subsets](../subsets/) across methods. Below 5,000 images,
each epoch requests 5,000 draws with replacement from the subset. With batch
size 128 and the last partial batch dropped, 4,992 draws reach the optimizer.

| Setting | Frozen linear probe | Fine-tune or supervised baseline |
|---|---|---|
| Trainable weights | Linear classifier | Encoder and classifier |
| Input | Stage 3, pool 1, 64 features. Extract once in eval mode without augmentation and standardize using training statistics. | CIFAR-10 images with random crop and horizontal flip |
| Optimizer | Adam, LR 0.001, weight decay 0.00001 | SGD, LR 0.1, momentum 0.9, weight decay 0.0005 |
| Schedule | 100 epochs, cosine decay, batch 256 | 100 epochs, cosine decay, batch 128 |
| Seeds | Training 0, subset 0 | Training 0, subset 0 |
