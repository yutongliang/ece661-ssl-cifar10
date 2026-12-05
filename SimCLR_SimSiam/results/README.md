# Saved metrics

`linear/` has the forty frozen-linear-evaluation records used in the
batch-size comparison figure: four method/pretraining-batch series at ten
saved epochs each.

`data_scarcity/` has only finalized 1,000-epoch outcomes: seven supervised
ResNet-50 baselines and sixteen whole-network SSL fine-tuning runs.  Earlier
optimization-failure retries, checkpoints, per-epoch histories, and Slurm
logs are intentionally not included.

Some raw JSON metadata records original cluster paths for provenance.  Those
paths are not required by either included analysis script.
