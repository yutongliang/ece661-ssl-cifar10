# Self-supervised learning on CIFAR-10

ECE 661, Team 38. We compare how well RotNet, SimCLR, and SimSiam learn image
features with a shared ResNet-50, then measure how much those features help when
few class labels are available. [Report (PDF)](docs/report/main-new.pdf) ·
[Poster (PDF)](docs/poster/ECE661_Poster_Team38_new.pdf)

CIFAR-10 test top-1 (%), pretraining batch 256, one seed:

| Method | 1% labels | 3% | 5% | 10% | 100%, linear only |
|---|---:|---:|---:|---:|---:|
| SimCLR | **89.1** | **90.3** | **90.6** | **91.2** | **92.7** |
| SimSiam | 59.1 | 73.1 | 78.1 | 83.9 | 85.8 |
| RotNet | 36.5 | 69.5 | 73.8 | 82.5 | 20.5* |
| Supervised from scratch | 31.4 | 42.3 | 55.1 | 72.0 | – |

\* The shared linear probe fits RotNet's features poorly. A converged probe on the same
features reaches 81.9% ([why](docs/RotNet.md#ablation--why-does-linear-accuracy-fall-late-in-pretraining)).

| Work | Status |
|---|---|
| ResNet-50 · Main comparison at batch 256 and 1024 | Complete, 97 runs: [results and recipes](docs/experiments.md) |
| ResNet-50 · RotCLR (SimCLR with rotated views as extra positives) | Complete at batch 256, 15 runs: [method, results and analysis](docs/RotCLR.md) |
| ResNet-20 · Earlier RotNet study | Complete: [results](results/rotnet/README.md) |

## Start here

| I want to… | Go to |
|---|---|
| See the ResNet-50 results, runs and recipes for every method | [Experiments](docs/experiments.md) |
| Read the RotNet analysis and figures | [RotNet](docs/RotNet.md) |
| Read about the RotCLR follow-up experiment | [RotCLR](docs/RotCLR.md) |
| See the ResNet-20 RotNet plots, scores, or original logs | [ResNet-20 results](results/rotnet/README.md) |
| Find the SimCLR and SimSiam code and metrics | [SimCLR and SimSiam](SimCLR_SimSiam/README.md) |
| Submit or monitor a GPU job | [DCC guide](docs/slurm.md) |
| Find the papers or course documents | [References](docs/references/README.md) |

## Run locally

From the repository root, use Python 3.10 or newer in an environment that can
install the pinned dependencies. CIFAR-10 downloads to `data/` on first use.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

| Task | Example command |
|---|---|
| Train RotNet | `python -m cifar_ssl.pretrain_rotnet --epochs 100 --out checkpoints/rotnet.pt` |
| Resume that run | `python -m cifar_ssl.pretrain_rotnet --epochs 100 --out checkpoints/rotnet.pt --resume` |
| Fit a classifier on frozen RotNet features | `python -m cifar_ssl.linear_eval --checkpoint checkpoints/rotnet.pt` |
| Measure the random-feature control | `python -m cifar_ssl.linear_eval --random-init` |
| Fine-tune RotNet using 1% of the labels | `python -m cifar_ssl.train_classifier --fraction 0.01 --init checkpoints/rotnet.pt` |
| Train from scratch using the same 1% | `python -m cifar_ssl.train_classifier --fraction 0.01` |
| Fine-tune with the earlier ResNet-50 RotNet pipeline | `python -m cifar_ssl.downstream --init ENCODER.pt --fraction 0.01 --batch-size 256 --lr 0.05 --out-dir results/r50/example` |
| Train RotCLR (needs a 24 GB GPU) | `python -m cifar_ssl.pretrain_rotclr --output-dir checkpoints/r50/rotclr_b256 --batch-size 256 --learning-rate 1.5 --rot-views 3` |
| Run CPU tests on synthetic data | `python -m unittest discover -s tests -v` |

Use `--fraction` with 0.01, 0.05, 0.08, 0.1, 0.2, or 1.0. Each value except
1.0 has a saved subset. Downstream runs append to `results/results.csv`. Fine-tuning and
supervised training can save a classifier with `--save PATH`. For a probe on
an intermediate layer, pass `--stage 2 --pool 2` to `cifar_ssl.linear_eval`.

## Find the code and inputs

| Path | Contents |
|---|---|
| [cifar_ssl/](cifar_ssl/) | RotNet and RotCLR training, the earlier RotNet evaluation, CIFAR-10 loading, and the encoders |
| [SimCLR_SimSiam/](SimCLR_SimSiam/) | SimCLR and SimSiam training, the supervised baseline, and the evaluation scripts shared by every method |
| [results/](results/) | Saved metrics and figures |
| [experiments/](experiments/) | ResNet-20 run grids and lists of checkpoints to probe. The SimCLR grid was not run |
| [subsets/](subsets/) | Class-balanced index files used by the ResNet-20 study and the earlier RotNet pipeline |
| [scripts/](scripts/) | Plotting and paper downloads. Cluster scripts live in [scripts/slurm/](scripts/slurm/). |
| [tests/](tests/) | Synthetic training, checkpoint, and Slurm submission checks |
