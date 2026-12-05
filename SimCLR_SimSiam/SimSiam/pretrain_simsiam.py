#!/usr/bin/env python3
"""CIFAR-10 SimSiam pretraining with the shared Appendix-B.9 data pipeline.

The SimSiam projector/predictor and stop-gradient loss follow the official
Facebook Research implementation.  This single-GPU implementation deliberately
uses the project's adjusted CIFAR ResNet-50 and the exact two-view augmentation
pipeline already used by ``pretrain_b9.py`` so that only the SSL method and
the planned batch size differ from the SimCLR comparison.

Checkpoints contain the full training state for resume plus a standalone
``encoder`` state dict compatible with ``linear_eval_b9.py``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

# The shared CIFAR-10 data pipeline and adjusted ResNet-50 live with the
# original SimCLR implementation.  Add that source directory explicitly so
# this SimSiam folder remains self-contained as a runnable project entrypoint.
SIMCLR_SOURCE_DIR = Path(__file__).resolve().parents[1] / "SimCLR"
if str(SIMCLR_SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SIMCLR_SOURCE_DIR))

from pretrain_b9 import (
    ContrastiveDataset,
    cifar_resnet50,
    ensure_cifar10,
    is_main_process,
    log_peak_memory,
    mean_across_ranks,
    seed_everything,
    setup_distributed,
    unwrap_model,
    worker_seed,
)


class SimSiam(nn.Module):
    """SimSiam with the official 3-layer projector and 2-layer predictor."""

    def __init__(self, projection_dim: int = 2048, predictor_dim: int = 512) -> None:
        super().__init__()
        self.encoder = cifar_resnet50()
        feature_dim = 2048
        self.projector = nn.Sequential(
            nn.Linear(feature_dim, feature_dim, bias=False),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim, feature_dim, bias=False),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim, projection_dim),
            nn.BatchNorm1d(projection_dim, affine=False),
        )
        # The final projector bias is immediately followed by affine-free BN,
        # matching the official implementation's unused-bias behavior.
        self.projector[6].bias.requires_grad_(False)
        self.predictor = nn.Sequential(
            nn.Linear(projection_dim, predictor_dim, bias=False),
            nn.BatchNorm1d(predictor_dim),
            nn.ReLU(inplace=True),
            nn.Linear(predictor_dim, projection_dim),
        )

    def forward(
        self, first_view: torch.Tensor, second_view: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        first_target = self.projector(self.encoder(first_view))
        second_target = self.projector(self.encoder(second_view))
        first_prediction = self.predictor(first_target)
        second_prediction = self.predictor(second_target)
        return (
            first_prediction,
            second_prediction,
            first_target.detach(),
            second_target.detach(),
        )


def negative_cosine_similarity(
    first_prediction: torch.Tensor,
    second_prediction: torch.Tensor,
    first_target: torch.Tensor,
    second_target: torch.Tensor,
) -> torch.Tensor:
    """Symmetric stop-gradient negative cosine similarity from SimSiam."""

    first_loss = -F.cosine_similarity(first_prediction, second_target, dim=1).mean()
    second_loss = -F.cosine_similarity(second_prediction, first_target, dim=1).mean()
    return 0.5 * (first_loss + second_loss)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    # Official SimSiam defaults.  The Slurm launchers override only the epoch
    # budget, batch size, paths, workers, and seed needed by this project.
    parser.add_argument("--base-learning-rate", type=float, default=0.05)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--projection-dim", type=int, default=2048)
    parser.add_argument("--predictor-dim", type=int, default=512)
    parser.add_argument("--fix-pred-lr", action="store_true")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--num-workers", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.batch_size < 2:
        raise ValueError("batch size must be at least two for BatchNorm")
    if args.base_learning_rate <= 0:
        raise ValueError("base learning rate must be positive")
    if args.epochs <= 0:
        raise ValueError("epochs must be positive")
    if args.checkpoint_every <= 0:
        raise ValueError("checkpoint interval must be positive")


def initial_learning_rate(args: argparse.Namespace) -> float:
    """Official SimSiam linear scaling from its base LR per batch size 256."""

    return args.base_learning_rate * args.batch_size / 256.0


def learning_rate_for_epoch(epoch: int, args: argparse.Namespace) -> float:
    progress = (epoch - 1) / args.epochs
    return initial_learning_rate(args) * 0.5 * (1.0 + math.cos(math.pi * progress))


def save_checkpoint(
    path: Path,
    model: SimSiam,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    args: argparse.Namespace,
) -> None:
    payload = {
        "epoch": epoch,
        "model": model.state_dict(),
        # This is the adjusted ResNet-50 only: no projector or predictor.
        "encoder": model.encoder.state_dict(),
        "optimizer": optimizer.state_dict(),
        "args": vars(args),
        "format": "simsiam-cifar-v1",
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def main() -> None:
    args = parse_args()
    validate_args(args)
    if not torch.cuda.is_available():
        raise RuntimeError("SimSiam pretraining requires a CUDA GPU")
    rank, local_rank, world_size = setup_distributed()
    if args.batch_size % world_size != 0:
        raise ValueError(
            f"global batch size {args.batch_size} must be divisible by world size {world_size}"
        )
    local_batch_size = args.batch_size // world_size
    seed_everything(args.seed)
    device = torch.device("cuda", local_rank)
    if is_main_process(rank):
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with (args.output_dir / "config.json").open("w") as stream:
            json.dump(
                vars(args)
                | {
                    "data_dir": str(args.data_dir),
                    "world_size": world_size,
                    "local_batch_size": local_batch_size,
                },
                stream,
                indent=2,
                default=str,
            )
    if world_size > 1:
        dist.barrier()

    cifar = ensure_cifar10(args.data_dir)
    dataset = ContrastiveDataset(cifar)
    sampler = (
        DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=args.seed,
            drop_last=True,
        )
        if world_size > 1
        else None
    )
    loader_generator = torch.Generator()
    loader_generator.manual_seed(args.seed + rank)
    loader = DataLoader(
        dataset,
        batch_size=local_batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        worker_init_fn=worker_seed,
        generator=loader_generator,
    )
    model: nn.Module = SimSiam(args.projection_dim, args.predictor_dim).to(device)
    if world_size > 1:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank], output_device=local_rank
        )
    model_without_ddp = unwrap_model(model)
    if args.fix_pred_lr:
        optimizer_parameters = [
            {
                "params": list(model_without_ddp.encoder.parameters())
                + list(model_without_ddp.projector.parameters())
            },
            {"params": model_without_ddp.predictor.parameters(), "fixed_lr": True},
        ]
    else:
        optimizer_parameters = model.parameters()
    optimizer = torch.optim.SGD(
        optimizer_parameters,
        lr=initial_learning_rate(args),
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=not args.no_amp)
    start_epoch = 1
    latest = args.output_dir / "latest.pt"
    if args.resume:
        if not latest.exists():
            raise FileNotFoundError(f"--resume requested, but {latest} does not exist")
        state = torch.load(latest, map_location="cpu", weights_only=False)
        if state.get("format") != "simsiam-cifar-v1":
            raise ValueError("latest checkpoint is not a compatible SimSiam CIFAR checkpoint")
        fixed = (
            "batch_size",
            "base_learning_rate",
            "momentum",
            "weight_decay",
            "projection_dim",
            "predictor_dim",
            "fix_pred_lr",
            "epochs",
        )
        changed = [key for key in fixed if state["args"].get(key) != getattr(args, key)]
        if changed:
            raise ValueError(f"refusing to resume with changed settings: {changed}")
        model_without_ddp.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = int(state["epoch"]) + 1

    if is_main_process(rank):
        print(
            "SimSiam CIFAR pretraining | "
            f"GPU={torch.cuda.get_device_name(device)} | global_batch={args.batch_size} | "
            f"local_batch={local_batch_size} | world_size={world_size} | "
            f"base_lr={args.base_learning_rate} | peak_lr={initial_learning_rate(args):.6f} | "
            f"epochs={args.epochs} | start={start_epoch} | "
            f"fix_pred_lr={args.fix_pred_lr}",
            flush=True,
        )
    torch.cuda.reset_peak_memory_stats(device)
    peak_memory_logged = False
    for epoch in range(start_epoch, args.epochs + 1):
        started = time.perf_counter()
        scheduled_learning_rate = learning_rate_for_epoch(epoch, args)
        for group in optimizer.param_groups:
            group["lr"] = initial_learning_rate(args) if group.get("fixed_lr") else scheduled_learning_rate
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        total_loss = 0.0
        for first_view, second_view in loader:
            first_view = first_view.to(device, non_blocking=True)
            second_view = second_view.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=not args.no_amp):
                first_prediction, second_prediction, first_target, second_target = model(
                    first_view, second_view
                )
                loss = negative_cosine_similarity(
                    first_prediction, second_prediction, first_target, second_target
                )
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if not peak_memory_logged:
                log_peak_memory(rank, world_size, device)
                peak_memory_logged = True
            mean_loss = mean_across_ranks(loss.detach(), world_size)
            if is_main_process(rank):
                total_loss += mean_loss.item()
        elapsed = time.perf_counter() - started
        if is_main_process(rank):
            print(
                f"epoch {epoch:4d} | loss {total_loss / len(loader):.5f} | "
                f"encoder_lr {scheduled_learning_rate:.6f} | {elapsed:.1f}s",
                flush=True,
            )
            save_checkpoint(latest, model_without_ddp, optimizer, epoch, args)
            if epoch % args.checkpoint_every == 0 or epoch == args.epochs:
                save_checkpoint(
                    args.output_dir / f"epoch_{epoch:04d}.pt", model_without_ddp, optimizer, epoch, args
                )
        if world_size > 1:
            dist.barrier()
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
