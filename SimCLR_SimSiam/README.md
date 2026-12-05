# CIFAR-10 SSL: SimCLR, SimSiam, and low-label fine-tuning

This package is the compact, GitHub-ready record of the ECE 661 CIFAR-10
self-supervised learning experiments.  It contains runnable training and
evaluation code, Slurm submission scripts, deterministic label splits, compact
metrics, and generated figures.  It intentionally omits datasets, training
checkpoints, and scheduler logs.

## Repository layout

* `Baseline/` — ResNet-50 supervised training and SSL fine-tuning, the fixed
  nested CIFAR-10 splits, and associated Slurm launchers.
* `SimCLR/` — CIFAR-adjusted ResNet-50 SimCLR pretraining, frozen linear
  evaluation, its plotting program, and submission scripts.
* `SimSiam/` — SimSiam pretraining and submission scripts.  It imports the
  shared CIFAR data pipeline and encoder from `SimCLR/`.
* `results/linear/` — the 40 frozen-linear-evaluation JSON records used by
  `SimCLR/plot_all_linear_evals.py`.
* `results/data_scarcity/` — 23 final test-metric JSON files: seven
  supervised baselines and all sixteen SimCLR/SimSiam fine-tuning conditions.
* `figures/` — the batch-size linear-evaluation figure and the archived
  supervised-loss trajectory figure.
* `analysis/build_data_scarcity_summary.py` — writes a portable CSV summary
  directly from the saved low-label metrics.

## Included results

Frozen linear evaluation contains all four SSL pretraining conditions at
epochs 100 through 1,000: SimCLR B=256 and B=1024, plus SimSiam B=256 and
B=1024.  Recreate the figure with:

```bash
python SimCLR/plot_all_linear_evals.py
```

Create the low-label results table with:

```bash
python analysis/build_data_scarcity_summary.py
```

The CSV is written to `results/data_scarcity_summary.csv`.  The downstream
fine-tuning batch is 256 for every SSL condition, so its `pretraining_batch`
field isolates the SSL pretraining batch size.  The supervised 1% / B=1024
condition is absent because only 500 unique labeled examples are available.

## Running training

Install Python dependencies from `requirements.txt`, download CIFAR-10 to a
local `data/` directory, then use the Python entrypoints or adapt the Slurm
launchers for your cluster.  The checked-in launchers preserve the original
cluster submission settings and paths; update their Python, dataset, and
output locations before submitting them elsewhere.

The split manifest at `Baseline/splits/cifar10_seed0_nested.json` is fixed,
class-balanced, and nested across 1%, 3%, 5%, and 10% labels.  It must be
shared by all baseline and SSL fine-tuning runs.

## Deliberately excluded

No CIFAR-10 copies, `.pt` checkpoints, Slurm `.out`/`.err` logs, caches, or
private environment files are part of this package.  The saved JSON metrics
and figures are sufficient to inspect and regenerate the reported tables and
linear-evaluation figure without committing multi-gigabyte training artifacts.
