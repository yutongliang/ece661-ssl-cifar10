# Running jobs on DCC

The ResNet-50 comparison ([results and recipes](experiments.md)) runs from its own DCC folder,
`/work/yl1064/ece661-r50`, which holds this checkout, the shared
[subsets](../subsets/), and a `data` link to the existing CIFAR-10 download. The
[ResNet-20 RotNet study](../results/rotnet/README.md) is complete; its commands
follow in the later sections.

## ResNet-50 RotNet

Steps 3–5 are the earlier RotNet pipeline. The final results come from step 7, the
[shared downstream recipe](experiments.md#downstream-recipe).

Run every command from the ResNet-50 folder. Submit through
`scripts/slurm/r50_sbatch.sh`, which accepts **any free GPU with at least 24 GB**
(RTX 5000 Ada, A5000, A6000, RTX 6000 Ada): it excludes every node with a
smaller GPU, using the live node list, plus the four nodes the team avoids
(`dcc-gehmlab-gpu-ferc-s-z25-18`, `dcc-carlsonlab-gpu-ferc-s-h36-24`,
`dcc-core-gpu-ferc-s-h36-6`, `dcc-majoroslab-gpu-ferc-a-r32-34`, the list in
ECE662's `scripts/grid_driver.py`). Each job also refuses a GPU under 22 GiB.

| Step | Command | What it does | Status |
|---|---|---|---|
| 1. Pilot | `bash scripts/slurm/r50_sbatch.sh scripts/slurm/r50_pilot.sbatch` | Capped at 22 GiB so its choices fit every allowed GPU. Finds the largest RotNet sub-batch (`ROTNET_MICRO`) and fine-tune sub-batch (`FT_MICRO`, at most 256), and times one epoch of each stage. Writes only `pilot/` | ✅ Done (`pilot/b1024_warmup`) |
| 2. Pretrain | `bash scripts/slurm/r50_sbatch.sh --export=ALL,MICRO=<ROTNET_MICRO> scripts/slurm/r50_rotnet_pretrain.sbatch` | Tasks 0 and 1: batch 256 (LR 0.1) and 1024 (LR 0.4), 1,000 epochs, encoders every 100 epochs in `checkpoints/r50/<run>/` | ✅ Done, job 62403214 (Nov 23) |
| 3. Linear eval | `bash scripts/slurm/r50_sbatch.sh --export=ALL,MODE=linear --array=0-20%4 scripts/slurm/r50_downstream.sbatch` | 20 checkpoints plus the random-init control; frozen encoder, 100% labels. The control (task 20) first recalibrates its batch-norm statistics and uses LR 0.001, since its features are ~120x larger than a trained encoder's and LR 0.1 diverges | ✅ Done, 21/21: jobs 62490826 (tasks 0–19) and 62554133 (task 20 rerun, Nov 24) |
| 4. Fine-tune | `bash scripts/slurm/r50_sbatch.sh --export=ALL,MODE=finetune,FT_MICRO=<FT_MICRO> --array=0-7%4 scripts/slurm/r50_downstream.sbatch` | Both epoch-1,000 encoders at 1, 3, 5, and 10% labels | ✅ Done, 8/8: job 62490827 (Nov 23) |
| 5. Collect | `python scripts/collect_r50.py` | Merges `results/r50/*/**/result.json` into `results/r50/linear.csv` and `finetune.csv`; lists missing runs | ✅ Done (Nov 25): 21 linear + 8 fine-tune rows, none missing |
| 6. Probe ablation | `bash scripts/slurm/r50_sbatch.sh --array=0-2 scripts/slurm/r50_probe_diag.sbatch` | Task 0: converged L-BFGS probes on standardized `layer4` and `layer3` features of all 20 checkpoints. Tasks 1–2: batch-256 linear eval at epochs 300 and 1,000 with a 300-epoch cap. Writes `results/r50/diagnostics/` | ✅ Done, job 62694976 (Nov 25); copied to the repo Nov 28 |
| 7. Shared protocol | `bash scripts/slurm/r50_sbatch.sh --array=0-27 scripts/slurm/r50_rotnet_shared_protocol.sbatch` | Tasks 0–7: fine-tune both epoch-1,000 encoders at 1, 3, 5, 10% labels. Tasks 8–27: linear evaluation of all 20 checkpoints. Writes `results/r50/shared_protocol/` | ✅ Done, 28/28: job 63398095 (Dec 6) |

- **Fixed sub-batches:** a run splits each batch into sub-batches of a fixed size
  and accumulates their gradients. The gradient matches the full batch; batch norm
  normalizes each sub-batch. Every run uses the same sub-batch size whatever GPU
  it lands on, and batch 256 and 1024 normalize over the same size.
- **Resuming:** pretraining and downstream runs save their full state every epoch.
  Ten (pretraining) or five (downstream) minutes before the time limit, a task
  requeues itself and resumes from its last completed epoch. Scavenger
  preemption resumes the same way.
- **Skipping:** a downstream task whose `result.json` exists with the same settings
  is skipped, so resubmitting an array only runs what is missing.
- **Order:** submit linear eval and fine-tuning after pretraining has written the
  encoders they need, or add `--dependency=afterok:<pretrain job>`.

## RotCLR

Same folder, GPU rules and submit script as above. [Method, results and analysis](RotCLR.md)

| Step | Command | What it does | Status |
|---|---|---|---|
| 1. Pretrain | `bash scripts/slurm/r50_sbatch.sh scripts/slurm/r50_rotclr.sbatch` | Batch 256, 1,000 epochs at about 93 s each on an A5000 (about 26 hours, 16.4 GiB peak). Saves an encoder every 100 epochs in `checkpoints/r50/rotclr_b256_lr1.5_seed0/` | ✅ Done, job 63580366 (Dec 10) |
| 2. Evaluate | `bash scripts/slurm/r50_sbatch.sh --array=0-13 --dependency=afterok:<pretrain job> scripts/slurm/r50_rotclr_eval.sbatch` | Tasks 0–3: fine-tune at 1, 3, 5, 10% labels. Tasks 4–13: linear evaluation at epochs 100–1,000. Finished tasks are skipped | ✅ Done, 14/14: job 63582446 and one early linear task per checkpoint (Dec 10) |
| 3. Analyze | `bash scripts/slurm/r50_sbatch.sh scripts/slurm/r50_rotation_analysis.sbatch --out-dir results/r50/rotation --recalibrate-bn NAME=CHECKPOINT ...` | Rotation analysis of frozen encoders, under a minute per checkpoint | ✅ Done, jobs 63606816 and 63606817 (Dec 10) |

## Run Part 2 (ResNet-20)

On DCC, use a checkout containing the current Python package, Slurm scripts,
and [saved label subsets](../subsets/). Run from its root. The batch scripts
use `ECE661_PYTHON` when set, otherwise they use the existing Miniforge
`ece661-project4` environment.

```bash
mkdir -p slurm-logs
sbatch scripts/slurm/rotnet_part2.sbatch
```

Part 2 checks the published anchor at
`checkpoints/figure_b7/rotnet_r20_b1024_lr0p1_seed0/encoder_epoch1000.pt` and both
subset checksums before training. Each group uses 1%, 10%, then 100% of the labels.
Job `62251891` ran this default. The extra fractions (5%, 8% = the common
4,000-label setting, 20%) use the same script after the default job finishes,
because both write the same CSV:

```bash
sbatch --array=0-8%1 --export=ALL,FRACTIONS="0.05 0.08 0.2" \
  --dependency=afterany:62251891 scripts/slurm/rotnet_part2.sbatch
```

With n fractions, tasks 0..n-1 fine-tune, n..2n-1 train from scratch, and
2n..3n-1 fit frozen probes. The table below is the default n = 3.

| Array tasks | Fit | Output |
|---|---|---|
| 0–2 | Fine-tune RotNet from the anchor | `results/results.csv` and `checkpoints/part2/` |
| 3–5 | Train from scratch | `results/results.csv` and `checkpoints/part2/` |
| 6–8 | Fit a frozen linear classifier | `results/results.csv` |

The array runs one task at a time because the CSV has a single writer.
Run standalone downstream jobs separately in the same checkout. On requeue,
a Part 2 task starts its fit from epoch 1. Use the Slurm task ID and run settings
to check for duplicate CSV rows if you retry manually.

## Launch a new RotNet sweep

From a fresh DCC run directory with the current checkout and training environment:

```bash
python scripts/slurm/rotnet_sweep.py validate
python scripts/slurm/submit_rotnet_sweep.py --dry-run
python scripts/slurm/submit_rotnet_sweep.py
```

| Stage | What it does |
|---|---|
| CPU preflight | Checks the pinned environment, runs synthetic tests, and downloads CIFAR-10 once |
| GPU pilots | Runs five epochs for all 15 configurations with the original 1,000-epoch schedule. Checks finite loss and the timing budget. |
| GPU array | Continues the same runs to epoch 1000 after the pilots pass. Defaults to `gpu-common`, `5000_ada`, and two concurrent tasks. |
| Frozen probes | Submit `sbatch scripts/slurm/rotnet_linear_probes.sbatch` after training. Tasks 0–14 each fit ten probes. Task 15 uses random features. |

Merge the 151 per-probe JSON outputs with
`python scripts/slurm/rotnet_linear_probes.py merge`. The merge reports missing
probes and writes `results/rotnet_linear_probes.csv`. Completed probes with the
same checkpoint hash and protocol are reused on retry.

A submission writes its receipt and checksummed source under
`results/rotnet_sweep_submissions/`. The dry run writes a local receipt with
simulated IDs. The live submission checks queue capacity and active campaigns
before sending jobs. Monitor through `squeue -u "$USER"`, then inspect
`slurm-logs/` or use `sacct -j JOB_ID` when a job exits. If a dependency fails,
start with that stage's log.

Each sweep run saves full training state to `encoder.pt.last` after each epoch.
Use the matching frozen submission source to resume an older sweep. A new source
hash requires a fresh run directory. For standalone RotNet, keep the original
total `--epochs` and training settings when using `--resume`. The `.last` file
restores the model, optimizer, scheduler, scaler, and random state. Use the
`.pt` encoder export for evaluation and fine-tuning.

## Other cluster tools

| Command | Use |
|---|---|
| `sbatch scripts/slurm/rotnet_pilot.sbatch` | Two-epoch GPU smoke check |
| `python scripts/slurm/dcc_job_status.py` | Inspect the account's queue on DCC |
| `bash scripts/slurm/launch_rotnet_dcc.sh` | Team-account shortcut from the Mac. Packages this checkout, uploads to the configured sweep root, and submits the pretraining stages. |
