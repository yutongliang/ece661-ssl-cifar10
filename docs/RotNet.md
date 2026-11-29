# RotNet · ResNet-50 results

RotNet half of the Project 4 comparison, written to drop into the poster and
report. Shared settings and the team run checklist are in the
[experiment plan](experiments.md). Updated 2026-11-29.

**Status:** all 31 RotNet runs and the probe ablation are done. Pengyu's
batch-256 scratch, SimCLR and SimSiam fine-tunes are in T1; his batch-1024
linear evals and fine-tunes are still running.

## At a glance

CIFAR-10 test top-1 (%), ResNet-50, seed 0.

| Measurement | Batch 256 | Batch 1024 |
|---|---:|---:|
| Linear evaluation, epoch 1,000 (shared recipe, prespecified) | 54.2 | 53.8 |
| Linear evaluation, best checkpoint (chosen post hoc) | 72.1 (ep. 300) | 72.3 (ep. 500) |
| Converged probe, epoch 1,000 · layer4 / layer3 (ablation) | 81.9 / 88.3 | 81.4 / 88.7 |
| Fine-tune with 1% / 10% of labels | 41.8 / 81.1 | 36.0 / 65.9 |
| Random-init encoder, linear evaluation | 24.8 | — |

**Key findings**

1. RotNet learns useful features without labels: every checkpoint beats the
   random encoder by 29–48 points under the same linear evaluation.
2. Batch size barely matters for RotNet (the two runs stay within 3 points),
   unlike SimCLR, whose negatives grow with the batch.
3. Linear-evaluation accuracy peaks at epoch 300–500 and falls 18 points by
   epoch 1,000. The ablation shows the class information is still there: on
   the epoch-1,000 features a converged probe scores within 1 point of its
   score at the peak checkpoints. The drop comes from the SGD probe.
4. With 10% of the labels, fine-tuning (81.1%) beats every SGD linear
   evaluation trained on all labels (at most 72.3%).

## Contributions (Teresa · RotNet)

- Implemented RotNet pretraining and the shared CIFAR-10 downstream pipeline
  (linear evaluation, fine-tuning, seed-0 class-balanced subsets) on the SimCLR
  B.9 ResNet-50.
- Pretrained RotNet for 1,000 epochs at batch 256 and 1024 (45 GPU hours) and
  ran the Figure B.7 analog (20 checkpoints plus a random-init control) and the
  Table 7 analog (8 fine-tunes).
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
| Linear evaluation (B.6) | Frozen encoder plus Linear(2048→10), all 50,000 labels; Nesterov SGD, LR 0.1 × batch/256, no weight decay; LR × 0.1 on a training-loss plateau; at most 100 epochs |
| Fine-tuning (B.5) | Whole network from the epoch-1,000 encoder; 1, 3, 5, 10% class-balanced labels; LR 0.05 × batch/256; at most 100 epochs of at least 5,000 sampled images |
| Protocol | Seed 0, one run per cell. Test accuracy is only measured on the final model and never used for stopping |

## Experiment 1 · Pretraining length and batch size (SimCLR Figure B.7)

![F1 · RotNet ResNet-50 linear evaluation top-1 by pretraining epoch and batch size](../results/r50/figures/r50_figure_b7.png)

**F1.** Linear-evaluation top-1 at each saved epoch, in SimCLR Figure B.7
format. There is one LR per batch size, so there are no error bars. The dashed
line is the random-init encoder. [PDF](../results/r50/figures/r50_figure_b7.pdf)

| Pretraining epoch | 100 | 200 | 300 | 400 | 500 | 600 | 700 | 800 | 900 | 1000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Linear top-1 · batch 256 | 70.5 | 70.9 | **72.1** | 71.4 | 70.7 | 70.7 | 68.7 | 64.5 | 58.1 | 54.2 |
| Linear top-1 · batch 1024 | 69.8 | 70.9 | 71.8 | 71.4 | **72.3** | 72.0 | 71.1 | 67.3 | 58.5 | 53.8 |
| Rotation top-1 · batch 256 | 91.1 | 91.3 | 90.9 | 92.1 | 91.0 | 93.1 | 94.0 | 94.7 | 96.0 | 95.9 |
| Rotation top-1 · batch 1024 | 90.0 | 92.2 | 91.4 | 92.2 | 92.6 | 93.3 | 93.5 | 94.7 | 95.8 | 95.8 |

- **Batch size:** the two runs are within 1 point through epoch 400 and within
  3 points afterwards. Both peak at 72% and end at 54%.
- **Length:** under the shared recipe, longer pretraining does not help after
  epoch 300–500. SimCLR's Figure B.7 rises with epochs. The ablation below
  explains the RotNet drop.

## Experiment 2 · Limited labels (SimCLR Table 7)

**T1.** Fine-tune test top-1 (%), whole network, at 1–10% labels. SimCLR,
SimSiam and scratch numbers are from Pengyu's table (Nov 29); the scratch
run's batch size is assumed to be 256.

*Batch 256*

| Labeled training data | Scratch ResNet-50 | SimCLR | SimSiam | RotNet |
|---|---:|---:|---:|---:|
| 1% (500 images) | 31.39 | **89.12** | 59.10 | 41.76 |
| 3% (1,500 images) | 42.30 | **90.30** | 73.12 | 56.13 |
| 5% (2,500 images) | 55.13 | **90.62** | 78.14 | 68.33 |
| 10% (5,000 images) | 71.99 | **91.21** | 83.93 | 81.07 |
| 100% (linear eval, frozen) | — | ⏳ | ⏳ | 54.2 |

*Batch 1024*

| Labeled training data | Scratch ResNet-50 | SimCLR | SimSiam | RotNet |
|---|---:|---:|---:|---:|
| 1% (500 images) | ⏳ | ⏳ | ⏳ | 35.96 |
| 3% (1,500 images) | ⏳ | ⏳ | ⏳ | 50.84 |
| 5% (2,500 images) | ⏳ | ⏳ | ⏳ | 59.50 |
| 10% (5,000 images) | ⏳ | ⏳ | ⏳ | 65.89 |
| 100% (linear eval, frozen) | — | ⏳ | ⏳ | 53.8 |

![F2 · RotNet ResNet-50 fine-tune test top-1 by label fraction, batch 256 and 1024](../results/r50/figures/r50_label_fraction.png)

**F2.** T1 as a plot (RotNet paper Figure 5b format). Shows RotNet only so
far; the supervised, SimCLR and SimSiam lines appear once Pengyu's CSV rows are
merged.
[PDF](../results/r50/figures/r50_label_fraction.pdf)

- Accuracy climbs steadily with labels, from 41.8% to 81.1% at batch 256.
- Batch 1024 trails, but it got 4 optimizer steps per epoch: 308–400 updates
  against 1,900 at batch 256 (caveat 2). This is a step budget, not evidence
  that large batches hurt fine-tuning.
- RotNet beats scratch by 9–14 points at every fraction (batch 256), and the
  order SimCLR > SimSiam > RotNet > scratch holds throughout. Gaps narrow as
  labels grow: SimSiam leads RotNet by 17.3 points at 1% and 2.8 at 10%.
- To confirm with Pengyu: the scratch run's batch size (assumed 256), and the
  batch-256 SimCLR linear eval, which should be at least about 90% for its flat
  89–91% curve to make sense.

## Ablation · Why does linear accuracy fall late in pretraining?

![F3 · RotNet rotation test accuracy rises while class linear-evaluation accuracy falls over pretraining](../results/r50/figures/r50_rotnet_pretext.png)

**F3.** Pretext task vs downstream task (RotNet paper Figure 5a format).
Rotation accuracy keeps rising to 96% while SGD linear evaluation falls after
epoch 500. [PDF](../results/r50/figures/r50_rotnet_pretext.pdf)

There are two possible explanations: the late features lost class information,
or the SGD probe cannot use them. The ablation (job 62694976) re-probes all 20
saved encoders without new pretraining:

- **Converged probe:** a multinomial logistic regression fitted with full-batch
  L-BFGS on standardized frozen features (no augmentation, L2 1e-3, converged
  in under 700 iterations at every checkpoint). It is run on `layer4` (what
  linear evaluation uses) and on `layer3`.
- **Longer SGD:** the shared linear evaluation rerun with a 300-epoch cap
  instead of 100 (batch 256, epochs 300 and 1,000).

![F4 · SGD linear evaluation drops late in pretraining while converged probes on layer4 and layer3 stay flat](../results/r50/figures/r50_probe_diagnostic.png)

**F4.** The same frozen encoders measured three ways. The converged probes stay
flat or rise while SGD linear evaluation falls.
[PDF](../results/r50/figures/r50_probe_diagnostic.pdf)

| Test top-1 (%) | 256 · ep. 300 | 256 · ep. 1000 | 1024 · ep. 500 | 1024 · ep. 1000 |
|---|---:|---:|---:|---:|
| SGD linear evaluation, 100-epoch cap (shared recipe) | 72.1 | 54.2 | 72.3 | 53.8 |
| SGD linear evaluation, 300-epoch cap | 72.2 | 59.0 | — | — |
| Converged probe, standardized `layer4` | 82.3 | 81.9 | 82.4 | 81.4 |
| Converged probe, standardized `layer3` | 87.1 | 88.3 | 86.9 | 88.7 |
| `layer4` dimensions constant on every training image | 1.3% | 37.1% | 10.5% | 27.4% |

**Result: the features keep their class information. The drop comes from the
SGD probe.**

- With a converged probe, epoch-1,000 `layer4` is within 0.4 (batch 256) and
  1.0 (batch 1024) points of the same probe at the peak SGD checkpoint. Under
  the recipe, the same comparison is an 18-point drop.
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
- **Reporting rule:** the main tables keep the shared-recipe numbers, which are
  identical for every method. This ablation qualifies them. It also shows that
  fine-tuning starts from an encoder that has not degraded.

## Conclusions for the RotNet-vs-SimCLR discussion

| Question | RotNet answer |
|---|---|
| Does longer pretraining help? | Not under the shared linear evaluation (peak at epoch 300–500). A converged probe is flat for `layer4` and rising for `layer3`. SimCLR rises with epochs in Figure B.7 |
| Does batch size matter? | Hardly: within 3 points everywhere, with the same peak. RotNet has no negatives, while SimCLR's negatives grow with the batch |
| Does pretraining help with few labels? | Yes: at batch 256 RotNet beats scratch by 9–14 points (T1); SimCLR and SimSiam gain more |
| Linear evaluation vs fine-tuning? | Fine-tuning with 10% of the labels (81.1%) beats every SGD linear evaluation on all labels. This is consistent with a rotation-specific final block that benefits from adapting |

## Caveats (for the report and Q&A)

1. **Single seed, one LR per batch size:** no error bars on ResNet-50. The
   ResNet-20 study (supplementary) has the error bars.
2. **Batch-1024 fine-tunes are update-limited:** 4 steps per epoch. The 1% run
   stopped at epoch 77 (308 updates); the others hit the cap at 400 updates
   with loss still falling. Batch 256 gets 1,900 updates.
3. **The random-init control uses LR 0.001 with batch-norm recalibration**,
   because LR 0.1 diverged. Treat it as a floor, not a same-recipe comparison.
4. **The best-checkpoint numbers were chosen on test accuracy.** The
   prespecified main number is epoch 1,000.
5. **Converged-probe accuracy is not comparable in absolute terms** to the
   recipe (standardized features, no augmentation, fitted to convergence).
   Compare trends only.
6. **ResNet-50 is below ResNet-20 at 1% labels** (41.8% vs 52.9%). The recipes
   differ, so this is only a cross-check.

## Compute (T3)

| Stage | Batch 256 | Batch 1024 | GPU |
|---|---|---|---|
| Pretraining, 1,000 epochs | 195 steps/epoch · 99 s/epoch · 24.8 h | 48 steps/epoch (× 4 sub-batches) · 82 s/epoch · 20.4 h | RTX A5000 |
| Linear evaluation, 10 checkpoints | 1.9 h | 1.9 h | RTX A5000 / RTX 5000 Ada |
| Fine-tuning, 4 label fractions | 0.24 h | 0.17 h | RTX 5000 / 6000 Ada |

With the random-init control (0.07 h) and the ablation (0.75 h), the total is
about **50 GPU hours**.

## Figure and table plan

| # | Item | Answers | Poster | Report | Status |
|---|---|---|:---:|:---:|---|
| F1 | Linear top-1 vs epoch by batch size | Req. 2 · Figure B.7 | ✓ | Main | ✅ RotNet panel; SimCLR and SimSiam panels appear when their rows are merged |
| T1 | Limited-label table (one per batch) | Req. 3 · Table 7 / B.4 | ✓ | Main | ⚠️ Batch 256 filled; 1024 has RotNet only |
| F2 | Top-1 vs label fraction | Req. 3 · Table 7 as a plot | ✓ | Main | ⚠️ RotNet lines; others need Pengyu's CSVs |
| F4 | Probe ablation | Req. 4 · explains the RotNet-vs-SimCLR contrast | ✓ | Main | ✅ |
| F3 | Pretext vs downstream over training | Req. 4 · RotNet Figure 5a | — | Main or supplementary | ✅ |
| T2 | Linear top-1 vs supervised on 100% labels | B.9 headline (94.0 vs 95.1) | — | Main | ⏳ waits on supervised 100% |
| T3 | Compute | Plan | — | Supplementary | ✅ above |
| S1, S2 | ResNet-20 Figure B.7 with error bars; label-fraction comparison | Robustness | — | Supplementary | ✅ [S1](../results/rotnet/rotnet_figure_b7.png) · [S2](../results/rotnet/rotnet_part2_label_fraction.png) |
| S3 | Fine-tune training curves, batch 256 vs 1024 | Caveat 2 | — | Supplementary | ⬜ optional |

Requirements (topic list, Project 4): **2** reproduce Figure B.7 with linear
evaluation, **3** the Section 6 / Table 7 limited-label study against a
supervised baseline, **4** compare RotNet with SimCLR on both experiments.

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
| Linear and fine-tune results | [linear.csv](../results/r50/linear.csv) · [finetune.csv](../results/r50/finetune.csv) |
| Pretraining logs (job 62403214) | [results/r50/pretrain/](../results/r50/pretrain/) |
| Ablation (job 62694976) | [lbfgs.csv](../results/r50/diagnostics/lbfgs.csv) · [300-epoch SGD](../results/r50/diagnostics/sgd300/) · [logs](../results/r50/diagnostics/logs/) · [script](../scripts/probe_diagnostic.py) · [sbatch](../scripts/slurm/r50_probe_diag.sbatch) |
| Figures F1–F4 | `python scripts/plot_r50.py` (needs Matplotlib). Rerun it after merging other methods' rows (`method` = `simclr`, `simsiam` or `supervised`) into the CSVs |

## To-do

1. Get Pengyu's CSVs (not in the repo yet), merge them into
   `results/r50/{linear,finetune}.csv`, and rerun `plot_r50.py` (F1, F2, T2).
   Fill the batch-1024 T1 table when his runs finish.
2. Team decision: keep the 100-epoch cap for batch-1024 fine-tunes, or rerun
   every method update-matched (about 50 GPU minutes for RotNet's 4 runs).
3. Suggested: run the same converged probe on the SimCLR and SimSiam encoders
   (about 10 GPU minutes per 20 checkpoints), so F4 compares methods.
4. Write the RotNet method, results and ablation sections, plus RotNet's part of
   the AI disclosure.
5. Optional: S3.
