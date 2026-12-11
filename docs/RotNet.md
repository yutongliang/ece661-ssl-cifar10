# RotNet · ResNet-50 results

RotNet's part of the comparison, with the probe analysis behind the report. Results for
every method and the recipes are in [Experiments](experiments.md). Updated 2026-12-09.

## At a glance

CIFAR-10 test top-1 (%), ResNet-50, seed 0, epoch-1,000 encoder unless noted.

| Measurement | Batch 256 | Batch 1024 |
|---|---:|---:|
| Fine-tune with 1 / 3 / 5 / 10% of labels | 36.5 / 69.5 / 73.8 / 82.5 | 36.8 / 68.3 / 73.8 / 82.0 |
| Linear evaluation, shared probe | 20.5 | 21.3 |
| Linear evaluation, RotNet probe | 54.2 | 53.8 |
| Linear evaluation, RotNet probe, best checkpoint (chosen post hoc) | 72.1 (ep. 300) | 72.3 (ep. 500) |
| Converged probe, layer4 / layer3 | 81.9 / 88.3 | 81.4 / 88.7 |
| Random-init encoder, RotNet probe | 24.8 | – |

The **shared probe** is the linear evaluation used for every method. The **RotNet probe** comes
from our [earlier pipeline](#earlier-evaluation-pipeline).

**Key findings**

1. Pretraining helps with few labels: fine-tuned RotNet beats training from scratch by 5 to 27
   points at batch 256. It is still behind SimSiam and SimCLR at every label fraction.
2. The pretraining batch size barely matters: fine-tuning changes by at most 1.3 points between
   batch 256 and 1024.
3. Linear accuracy falls late in pretraining under both SGD probes (72% to 54%, and 46% to 21%).
   The class information is still there: a converged probe on the epoch-1,000 features scores
   within 2 points of its best checkpoint.

## Contributions (Teresa · RotNet)

- Implemented RotNet pretraining and the earlier RotNet evaluation pipeline on the SimCLR
  B.9 ResNet-50.
- Pretrained RotNet for 1,000 epochs at batch 256 and 1024 (45 GPU hours), then evaluated it
  with the earlier pipeline (20 checkpoints, a random-init control, 8 fine-tunes) and again
  with the shared protocol (20 checkpoints, 8 fine-tunes).
- Ablation: separated feature quality from probe optimization to explain the
  late linear-evaluation drop.
- Supplementary ResNet-20 study: 15 pretraining runs, 150 probes, and a
  limited-label comparison with a supervised baseline.

## Method

RotNet rotates each image by 0°, 90°, 180° and 270°. The encoder and a linear
4-way head predict which rotation was applied (cross-entropy). It needs no
labels, no negative pairs and no second augmented view.

| Setting | Value |
|---|---|
| Encoder | ResNet-50 with the B.9 CIFAR stem (3×3 stride-1 first conv, no max-pool); 2048-d pooled feature, shared by every method |
| Pretraining | 1,000 epochs; batch 256 (LR 0.1) and 1024 (LR 0.4 = 0.1 × batch/256); SGD with momentum 0.9 and weight decay 5e-4; 10-epoch warmup, then cosine; random crop and flip. Batch 1024 accumulates 4 sub-batches of 256, so batch norm sees the same 256 images × 4 rotations |
| Evaluation | The [shared downstream recipe](experiments.md#downstream-recipe), the same for every method |
| Protocol | Seed 0, one run per cell. Test accuracy is only measured on the final model and never used for stopping |

### Earlier evaluation pipeline

RotNet was first evaluated with its own pipeline, before the team unified the protocol.

| | Earlier pipeline | Now |
|---|---|---|
| Linear evaluation | Pretraining batch, LR 0.1 × batch/256, crop with padding and flip, LR × 0.1 on a training-loss plateau, at most 100 epochs | Kept as the "RotNet probe", because it fits RotNet's features better than the shared probe |
| Fine-tuning | Pretraining batch, LR 0.05 × batch/256, at most 100 epochs of 5,000 images | Superseded by the shared protocol |

The earlier fine-tuning scored 41.8 / 56.1 / 68.3 / 81.1% at batch 256 and 36.0 / 50.8 / 59.5 /
65.9% at batch 1024. The large batch gap came from the training budget, since batch 1024 got at
most 400 updates against 1,900. It disappears under the shared protocol, so do not compare these
numbers with the other methods.

## Experiment 1 · Pretraining length and batch size (SimCLR Figure B.7)

![F1 · ResNet-50 linear evaluation top-1 by pretraining epoch and batch size](../results/r50/figures/r50_figure_b7.png)

**F1.** Linear-evaluation top-1 at each saved epoch, in SimCLR Figure B.7
format. RotNet uses the RotNet probe; SimCLR and SimSiam use the shared probe.
There is one run per bar, so there are no error bars. The dashed line is the
random-init encoder. [PDF](../results/r50/figures/r50_figure_b7.pdf)

| Pretraining epoch | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 1000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RotNet probe · batch 256 | 70.5 | 70.9 | **72.1** | 71.4 | 70.7 | 70.7 | 68.7 | 64.5 | 58.1 | 54.2 |
| RotNet probe · batch 1024 | 69.8 | 70.9 | 71.8 | 71.4 | **72.3** | 72.0 | 71.1 | 67.3 | 58.5 | 53.8 |
| Shared probe · batch 256 | **46.2** | 41.7 | 39.2 | 38.7 | 34.3 | 37.3 | 38.4 | 34.0 | 26.0 | 20.5 |
| Shared probe · batch 1024 | **46.2** | 45.8 | 38.0 | 39.1 | 41.1 | 37.5 | 38.0 | 26.3 | 24.4 | 21.3 |
| Rotation top-1 · batch 256 | 91.1 | 91.3 | 90.9 | 92.1 | 91.0 | 93.1 | 94.0 | 94.7 | 96.0 | 95.9 |
| Rotation top-1 · batch 1024 | 90.0 | 92.2 | 91.4 | 92.2 | 92.6 | 93.3 | 93.5 | 94.7 | 95.8 | 95.8 |

- **Batch size:** with the RotNet probe, the two runs are within 1 point through epoch 400 and
  within 3 points afterwards. Both peak at 72% and end at 54%.
- **Length:** longer pretraining does not raise RotNet's linear accuracy after epoch 300–500,
  and it falls sharply after epoch 700. SimCLR rises from 84.3% to 92.7% over the same range
  (batch 256). The ablation below explains the RotNet drop.

## Experiment 2 · Limited labels (SimCLR Table 7)

**T1.** Fine-tune test top-1 (%), whole network, shared protocol. Every fine-tune uses batch 256,
so the batch is the *pretraining* batch, except for scratch, where it is the training batch.

*Batch 256*

| Labeled training data | Scratch ResNet-50 | SimCLR | SimSiam | RotNet |
|---|---:|---:|---:|---:|
| 1% (500 images) | 31.39 | **89.12** | 59.10 | 36.52 |
| 3% (1,500 images) | 42.30 | **90.30** | 73.12 | 69.53 |
| 5% (2,500 images) | 55.13 | **90.62** | 78.14 | 73.76 |
| 10% (5,000 images) | 71.99 | **91.21** | 83.93 | 82.46 |

*Batch 1024*

| Labeled training data | Scratch ResNet-50 | SimCLR | SimSiam | RotNet |
|---|---:|---:|---:|---:|
| 1% (500 images) | –¹ | **89.91** | 58.27 | 36.82 |
| 3% (1,500 images) | 38.37 | **90.98** | 71.83 | 68.25 |
| 5% (2,500 images) | 50.06 | **91.44** | 78.46 | 73.79 |
| 10% (5,000 images) | 60.91 | **92.32** | 84.20 | 82.00 |

¹ The subset is smaller than one batch of 1024.

![F2 · ResNet-50 fine-tune test top-1 of every method by label fraction, batch 256 and 1024](../results/r50/figures/r50_label_fraction.png)

**F2.** T1 as a plot (RotNet paper Figure 5b format).
[PDF](../results/r50/figures/r50_label_fraction.pdf)

- The order SimCLR > SimSiam > RotNet > scratch holds at every fraction.
- RotNet is the most label-hungry: at batch 256 it gains 45.9 points from 1% to 10% of the labels,
  and its lead over scratch is 5.1 points at 1%, 27.2 at 3%, 18.6 at 5% and 10.5 at 10%.
- SimSiam's lead over RotNet (batch 256) is 22.6 points at 1% and 1.5 at 10%.
- Pretraining batch 1024 changes RotNet's accuracy by +0.3, −1.3, 0.0 and −0.5 points.

## Ablation · Why does linear accuracy fall late in pretraining?

![F3 · RotNet rotation test accuracy rises while class linear-evaluation accuracy falls over pretraining](../results/r50/figures/r50_rotnet_pretext.png)

**F3.** Pretext task vs downstream task (RotNet paper Figure 5a format).
Rotation accuracy keeps rising to 96% while linear evaluation with the RotNet probe
falls after epoch 500. [PDF](../results/r50/figures/r50_rotnet_pretext.pdf)

There are two possible explanations: the late features lost class information,
or the SGD probe cannot use them. The ablation (job 62694976) re-probes all 20
saved encoders without new pretraining:

- **Converged probe:** a multinomial logistic regression fitted with full-batch
  L-BFGS on standardized frozen features (no augmentation, L2 1e-3, converged
  in under 700 iterations at every checkpoint). It is run on `layer4` (what
  linear evaluation uses) and on `layer3`.
- **Longer SGD:** the RotNet probe rerun with a 300-epoch cap
  instead of 100 (batch 256, epochs 300 and 1,000).

![F4 · SGD linear evaluation drops late in pretraining while converged probes on layer4 and layer3 stay flat](../results/r50/figures/r50_probe_diagnostic.png)

**F4.** The same frozen encoders measured with four probes. The converged probes stay
flat or rise while both SGD probes fall.
[PDF](../results/r50/figures/r50_probe_diagnostic.pdf)

| Test top-1 (%) | 256 · ep. 300 | 256 · ep. 1000 | 1024 · ep. 500 | 1024 · ep. 1000 |
|---|---:|---:|---:|---:|
| Shared SGD probe | 39.2 | 20.5 | 41.1 | 21.3 |
| RotNet SGD probe, 100-epoch cap | 72.1 | 54.2 | 72.3 | 53.8 |
| RotNet SGD probe, 300-epoch cap | 72.2 | 59.0 | — | — |
| Converged probe, standardized `layer4` | 82.3 | 81.9 | 82.4 | 81.4 |
| Converged probe, standardized `layer3` | 87.1 | 88.3 | 86.9 | 88.7 |
| `layer4` dimensions constant on every training image | 1.3% | 37.1% | 10.5% | 27.4% |

**Result: the features keep their class information. The drop comes from the
SGD probes.**

- With a converged probe, epoch-1,000 `layer4` is within 0.4 (batch 256) and
  1.0 (batch 1024) points of the same probe at the peak SGD checkpoint. With
  the RotNet SGD probe, the same comparison is an 18-point drop.
- A longer SGD budget recovers only 4.8 points. The run stopped on its plateau
  rule at epoch 199 with training loss still 1.16, so the 100-epoch cap is not
  the main cause.
- Late pretraining leaves a growing share of `layer4` dimensions dead (up to
  37%). That fits a harder SGD problem on unstandardized features, but it does
  not prove the cause. The SGD probe also differs in augmentation and schedule,
  and those factors are not isolated.
- `layer3` beats `layer4` and keeps improving. The last stage specializes in
  rotation, which matches RotNet's finding that earlier blocks transfer better
  (Gidaris et al., Table 1).
- **Reporting rule:** the main tables keep the shared-probe numbers, which use the same
  recipe for every method. This ablation qualifies them for RotNet.

## Conclusions for the RotNet-vs-SimCLR discussion

| Question | RotNet answer |
|---|---|
| Does longer pretraining help? | Not under either SGD probe. A converged probe is flat for `layer4` and rising for `layer3`. SimCLR keeps rising, from 84.3% to 92.7% at batch 256 |
| Does batch size matter? | Hardly: fine-tuning changes by at most 1.3 points. SimCLR gains 0.7 to 1.1 points at every fraction, consistent with its larger pool of negatives |
| Does pretraining help with few labels? | Yes: at batch 256 RotNet beats scratch by 5 to 27 points, but SimCLR and SimSiam gain more |
| Linear evaluation vs fine-tuning? | Fine-tuning with 10% of the labels (82.5%) beats every SGD linear evaluation of RotNet on all labels (at most 72.3%). This is consistent with a rotation-specific final block that benefits from adapting |

## Caveats (for the report and Q&A)

1. **Single seed, one LR per batch size:** no error bars on ResNet-50. The
   ResNet-20 study (supplementary) has the error bars.
2. **The shared probe suits RotNet poorly.** Its recipe was tuned for contrastive features, so
   20.5% does not measure RotNet's feature quality.
3. **The random-init control uses LR 0.001 with batch-norm recalibration**,
   because LR 0.1 diverged. Treat it as a floor, not a same-recipe comparison.
4. **The best-checkpoint numbers were chosen on test accuracy.** The
   prespecified main number is epoch 1,000.
5. **Converged-probe accuracy is not comparable in absolute terms** to the
   SGD probes (standardized features, no augmentation, fitted to convergence).
   Compare trends only.
6. **ResNet-50 is below ResNet-20 at 1% labels** (36.5% vs 52.9%). The recipes
   differ, so this is only a cross-check.

## Compute

| Stage | Batch 256 | Batch 1024 | GPU |
|---|---|---|---|
| Pretraining, 1,000 epochs | 195 steps/epoch · 99 s/epoch · 24.8 h | 48 steps/epoch (× 4 sub-batches) · 82 s/epoch · 20.4 h | RTX A5000 |
| Linear evaluation, 10 checkpoints · shared protocol | 3.1 h | 3.0 h | Any 24 GB+ |
| Fine-tuning, 4 label fractions · shared protocol | 1.2 h | 1.1 h | Any 24 GB+ |
| Linear evaluation, 10 checkpoints · earlier pipeline | 1.9 h | 1.9 h | RTX A5000 / RTX 5000 Ada |
| Fine-tuning, 4 label fractions · earlier pipeline | 0.24 h | 0.17 h | RTX 5000 / 6000 Ada |

With the random-init control (0.07 h) and the ablation (0.75 h), the total is
about **59 GPU hours**.

## Supplementary · ResNet-20 study

The [ResNet-20 study](../results/rotnet/README.md) ran five batch sizes × three
LRs, with ten checkpoints each (150 probes), so it is the RotNet result with
Figure B.7-style error bars. Its designated encoder reached 65.97% linear top-1,
against 34.25% for random init. In the label study, RotNet fine-tuning beat
supervised training by 10.9 points at 1% labels (52.9% vs 42.0%). The margins
at 5–100% were within ±2 points, which is single-seed noise.

## Data and reproduction

| What | Where |
|---|---|
| Shared-protocol results (job 63398095) | [linear.csv](../results/r50/shared_protocol/linear.csv) · [finetune.csv](../results/r50/shared_protocol/finetune.csv) · [sbatch](../scripts/slurm/r50_rotnet_shared_protocol.sbatch) |
| Earlier-pipeline results | [linear.csv](../results/r50/linear.csv) · [finetune.csv](../results/r50/finetune.csv) |
| SimCLR, SimSiam and scratch results | [results/r50/pengyu/](../results/r50/pengyu/) |
| Pretraining logs (job 62403214) | [results/r50/pretrain/](../results/r50/pretrain/) |
| Ablation (job 62694976) | [lbfgs.csv](../results/r50/diagnostics/lbfgs.csv) · [300-epoch SGD](../results/r50/diagnostics/sgd300/) · [logs](../results/r50/diagnostics/logs/) · [script](../scripts/probe_diagnostic.py) · [sbatch](../scripts/slurm/r50_probe_diag.sbatch) |
| Figures F1–F4 | `python scripts/plot_r50.py` (needs Matplotlib) |
