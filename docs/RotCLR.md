# RotCLR · SimCLR with rotated views

Follow-up experiment to the main comparison, prompted by the TA's question about
combining RotNet and SimCLR. Updated 2026-12-10.

**Status:** done. Pretraining (job 63580366), all 14 evaluations and the rotation analysis have
finished.

**Answer:** RotCLR scores below SimCLR on upright images, by 0.8 to 2.4 points after fine-tuning and
6.7 points in linear evaluation. It is about twice as accurate on rotated images.

## Question

If SimCLR is told that rotated copies of an image are the same image, does it learn
better features by ignoring orientation, or does it lose information it needs?

RotNet and RotCLR use rotation in opposite ways: RotNet has to *recognize* the angle,
while RotCLR has to *ignore* it.

## Method

"RotCLR" is our name for this variant. The idea of using rotated copies as positives is
not new; see [Related work](#related-work).

1. Each image gives five views. Every view gets its own random SimCLR augmentation
   (crop, flip, color jitter, grayscale).
2. Two views stay upright, exactly as in SimCLR. The other three are rotated by 90°,
   180° and 270°.
3. One contrastive loss treats all five views of an image as positives of each other and
   the views of every other image as negatives. It is SimCLR's NT-Xent loss averaged over
   several positives, the form of SupCon Eq. 2, with image identity in place of class
   labels. No class labels are used.

With no rotated views, the training step is identical to our SimCLR step, which
[tests/test_rotclr.py](../tests/test_rotclr.py) checks.

| Setting | SimCLR (baseline) | RotCLR |
|---|---|---|
| Views per image | 2 upright | 2 upright + 3 rotated |
| Loss | NT-Xent, 1 positive | NT-Xent, 4 positives |
| Encoder and projector | ResNet-50 with the CIFAR stem; 2048 → 2048 → 128 | same |
| Batch size | 256 images | 256 images (1,280 views) |
| Optimizer | LARS, base LR 1.5, weight decay 1e-6 | same |
| Schedule | 1,000 epochs, 10 warm-up, cosine | same |
| Temperature, seed | 0.5, 0 | same |
| Data-loading workers | 4 | 14 (changes only which random crops are drawn) |

The model, optimizer, schedule and augmentations are imported from
[pretrain_b9.py](../SimCLR_SimSiam/SimCLR/pretrain_b9.py), the script behind the SimCLR results.

## Evaluation

The same scripts, label split and settings as every other method in the report.

| | Linear evaluation | Fine-tuning |
|---|---|---|
| Trained | Last layer only | All layers |
| Labels | 100% | 1, 3, 5, 10% |
| Settings | Batch 512, LR 0.2, 100 epochs | Batch 256, LR 0.05, 1,000 epochs, 10 warm-up |
| Checkpoints | Every 100 epochs | Epoch 1,000 |

## Results

CIFAR-10 test top-1 (%), pretraining batch 256, seed 0. The comparison is made at equal
epochs, with epoch 1,000 as the main result.

**Linear evaluation**

| Epoch | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 1,000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SimCLR | 84.3 | 87.7 | 90.1 | 91.1 | 91.8 | 92.4 | 92.5 | 92.4 | 92.6 | 92.7 |
| RotCLR | 83.4 | 86.5 | 86.8 | 86.8 | 85.9 | 86.2 | 85.7 | 85.6 | 86.0 | 85.9 |

**Fine-tuning from epoch 1,000**

| Labels | 1% | 3% | 5% | 10% |
|---|---:|---:|---:|---:|
| SimCLR | 89.1 | 90.3 | 90.6 | 91.2 |
| RotCLR | 86.7 | 88.9 | 89.5 | 90.4 |

## Analysis

[scripts/rotation_analysis.py](../scripts/rotation_analysis.py) fits converged (L-BFGS) probes on the
frozen encoders, so its upright accuracies differ slightly from the linear evaluation above.

**Rotation sensitivity at epoch 1,000**

| | SimCLR | RotCLR |
|---|---:|---:|
| Class accuracy on rotated test images (%) | 35.9 | 73.0 |
| Accuracy of a probe that predicts the angle (%, chance 25) | 68.0 | 48.8 |
| Cosine similarity between an image and its rotated copies | 0.31 | 0.82 |

**Upright accuracy (%) before and after recomputing the batch-norm statistics on upright images**

| Epoch | 100 | 200 | 300 | 500 | 700 | 1,000 |
|---|---:|---:|---:|---:|---:|---:|
| SimCLR | 85.0 | 88.0 | 90.3 | 91.5 | 92.0 | 91.9 |
| SimCLR, recomputed | 85.5 | 88.7 | 90.5 | 91.4 | 92.0 | 91.8 |
| RotCLR | 85.1 | 86.6 | 86.8 | 85.0 | 84.5 | 84.1 |
| RotCLR, recomputed | 88.5 | 90.5 | 90.9 | 90.7 | 90.5 | 90.1 |

- **Most of the linear gap comes from batch norm.** RotCLR's running statistics mix upright and rotated
  batches. Recomputing them cuts the epoch-1,000 gap from 7.8 to 1.7 points.
- **The rotation gain depends on the same statistics.** After recomputing, RotCLR's accuracy on rotated
  images falls from 73.0% to 42.6% (SimCLR: 35.8%).
- **RotCLR leads early and then falls behind.** With recomputed statistics it is 3.0 points ahead at
  epoch 100 and 1.7 behind at epoch 1,000.
- **Deer, cat, bird and horse lose the most** on upright images, 11 to 13 points each.

## Related work

Linear-evaluation accuracy (%), taken from the papers.

| Paper | Use of rotation | Setting | Change |
|---|---|---|---|
| [Miyai et al., WACV 2023](https://arxiv.org/abs/2210.12681), "rotation PDA" (closest to ours) | Positives | SimCLR, ResNet-50, CIFAR-100 | 65.9 → 64.5 |
| [E-SSL, ICLR 2022](https://arxiv.org/abs/2111.00899), "insensitive" variant | Invariance | SimCLR, ResNet-18, CIFAR-10 | 92.0 → 86.3 |
| E-SSL, main method | Predicted | SimCLR, ResNet-18, CIFAR-10 | 92.0 → 94.1 |
| [Addepalli et al., ECCV 2022](https://arxiv.org/abs/2210.09866) | Predicted | SimCLR, ResNet-18, CIFAR-10 | 88.8 → 90.9 |
| [LooC, ICLR 2021](https://arxiv.org/abs/2008.05659) | Augmentation | MoCo, ImageNet-100 | 81.0 → 79.4 |

In these papers, ignoring rotation lowers accuracy and predicting it raises accuracy, so we
expect RotCLR to score below SimCLR.

RotCLR differs from rotation PDA in these ways:

| | Miyai et al. | RotCLR |
|---|---|---|
| Views | 2 upright + 2 rotated | 2 upright + 3 rotated |
| Angles | 2 drawn at random | All of 90°, 180°, 270° |
| Rotated views | Rotations of the two upright views | Augmented independently |
| Anchors | Upright views only | Every view |
| Data | CIFAR-100, Tiny ImageNet | CIFAR-10 |
| Evaluation | Linear | Linear and limited-label fine-tuning |

Also cite [SupCon](https://arxiv.org/abs/2004.11362) for the loss and
[Poly-View, ICLR 2024](https://arxiv.org/abs/2403.05490) for contrastive learning with more than
two views.

## Caveats

- **Rotation and view count change together.** RotCLR has five views and SimCLR has two, so
  the result compares two recipes. It does not isolate the effect of rotation.
- **One seed.** Differences within about 0.8 points at 90% accuracy are within test-set noise.
- **More compute per epoch.** Five views need about 2.5 times SimCLR's forward passes.
- **Resuming restarts the random crop sequence** if the job is preempted, as it did for SimCLR.

## Data and reproduction

| What | Where |
|---|---|
| Pretraining | [pretrain_rotclr.py](../cifar_ssl/pretrain_rotclr.py) · [r50_rotclr.sbatch](../scripts/slurm/r50_rotclr.sbatch) |
| Evaluation | [r50_rotclr_eval.sbatch](../scripts/slurm/r50_rotclr_eval.sbatch), writes `results/r50/rotclr/` |
| Analysis | [rotation_analysis.py](../scripts/rotation_analysis.py) · [r50_rotation_analysis.sbatch](../scripts/slurm/r50_rotation_analysis.sbatch) |
| SimCLR baseline | [linear.csv](../results/r50/pengyu/linear.csv) · [finetune.csv](../results/r50/pengyu/finetune.csv) |

Commands are in the [DCC guide](slurm.md#rotclr).
The shared linear script prints "simclr" as the method for RotCLR because both use the same
checkpoint format. Identify RotCLR results by file name.
