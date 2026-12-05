#!/usr/bin/env python3
"""Paper-aligned SimCLR pretraining for CIFAR-10 Appendix B.9.

The checkpoint files intentionally include the full model and optimizer state
so an interrupted run can be resumed with the same configuration.  Encoder
weights are also saved in the checkpoint for the frozen linear evaluator.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import Optimizer
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torchvision import datasets, models, transforms
from torchvision.transforms import InterpolationMode


class TwoViews:
    """Create the two independent B.9 SimCLR augmentations for one image."""

    def __init__(self) -> None:
        color = transforms.Compose(
            [
                transforms.RandomApply(
                    [transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8
                ),
                transforms.RandomGrayscale(p=0.2),
            ]
        )
        self.view = transforms.Compose(
            [
                transforms.RandomResizedCrop(
                    32,
                    scale=(0.08, 1.0),
                    ratio=(3.0 / 4.0, 4.0 / 3.0),
                    interpolation=InterpolationMode.BILINEAR,
                ),
                transforms.RandomHorizontalFlip(),
                color,
                transforms.ToTensor(),
            ]
        )

    def __call__(self, image):
        return self.view(image), self.view(image)


class ContrastiveDataset(Dataset):
    """Wrap CIFAR-10 and deliberately omit labels during SimCLR pretraining."""

    def __init__(self, cifar: datasets.CIFAR10) -> None:
        self.cifar = cifar
        self.transform = TwoViews()

    def __len__(self) -> int:
        return len(self.cifar)

    def __getitem__(self, index: int):
        image, _label = self.cifar[index]
        return self.transform(image)


def cifar_resnet50() -> nn.Module:
    """ResNet-50 with the B.9 3x3/stride-1 stem and no initial max pool."""

    encoder = models.resnet50(weights=None)
    encoder.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    encoder.maxpool = nn.Identity()
    encoder.fc = nn.Identity()
    return encoder


class SimCLR(nn.Module):
    def __init__(self, projection_dim: int = 128) -> None:
        super().__init__()
        self.encoder = cifar_resnet50()
        # Section 2.1: one hidden layer with a ReLU, then the contrastive space.
        self.projector = nn.Sequential(
            nn.Linear(2048, 2048),
            nn.ReLU(inplace=True),
            nn.Linear(2048, projection_dim),
        )

    def encode(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.projector(self.encoder(inputs))

    def forward(
        self, first_view: torch.Tensor, second_view: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Encode one view, or both views in one DDP-aware forward call."""

        first_projection = self.encode(first_view)
        if second_view is None:
            return first_projection
        return first_projection, self.encode(second_view)


class LARS(Optimizer):
    """Minimal LARS optimizer matching the paper's momentum/LARS setup."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float,
        momentum: float = 0.9,
        weight_decay: float = 1e-6,
        eta: float = 0.001,
    ) -> None:
        if lr < 0:
            raise ValueError("lr must be non-negative")
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay, eta=eta)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            weight_decay = group["weight_decay"]
            eta = group["eta"]
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                gradient = parameter.grad
                # Do not apply trust-ratio scaling or weight decay to bias/BN vectors.
                if parameter.ndim > 1:
                    parameter_norm = torch.norm(parameter)
                    gradient_norm = torch.norm(gradient)
                    if parameter_norm > 0 and gradient_norm > 0:
                        trust_ratio = eta * parameter_norm / (
                            gradient_norm + weight_decay * parameter_norm
                        )
                    else:
                        trust_ratio = 1.0
                    update = gradient.add(parameter, alpha=weight_decay)
                    update = update.mul(trust_ratio)
                else:
                    update = gradient
                state = self.state[parameter]
                if momentum:
                    buffer = state.get("momentum_buffer")
                    if buffer is None:
                        buffer = state["momentum_buffer"] = torch.clone(update).detach()
                    else:
                        buffer.mul_(momentum).add_(update)
                    update = buffer
                parameter.add_(update, alpha=-lr)
        return loss


def nt_xent(z1: torch.Tensor, z2: torch.Tensor, temperature: float) -> torch.Tensor:
    """Normalized temperature-scaled cross entropy over both positive directions."""

    representations = F.normalize(torch.cat([z1, z2], dim=0), dim=1)
    logits = representations @ representations.T
    logits = logits / temperature
    logits.fill_diagonal_(float("-inf"))
    count = z1.shape[0]
    targets = (torch.arange(2 * count, device=logits.device) + count) % (2 * count)
    return F.cross_entropy(logits, targets)


def setup_distributed() -> tuple[int, int, int]:
    """Initialize single-node DDP when launched through ``torchrun``.

    ``--batch-size`` remains the *global* batch size.  A torchrun launch with
    two processes therefore gives each A5000 a local batch of half that size.
    """

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size == 1:
        return 0, 0, 1
    if not dist.is_available():
        raise RuntimeError("torch.distributed is unavailable, but WORLD_SIZE is greater than one")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    return dist.get_rank(), local_rank, world_size


def is_main_process(rank: int) -> bool:
    return rank == 0


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, DDP) else model


def mean_across_ranks(value: torch.Tensor, world_size: int) -> torch.Tensor:
    """Return the mean metric across DDP ranks without affecting gradients."""

    if world_size == 1:
        return value
    value = value.clone()
    dist.all_reduce(value, op=dist.ReduceOp.SUM)
    return value / world_size


def all_gather_with_local_grad(
    representations: torch.Tensor, rank: int, world_size: int
) -> torch.Tensor:
    """Gather a global SimCLR representation batch while retaining local gradients.

    The collective communicates detached remote tensors.  Replacing this
    rank's slice with the original tensor makes gradients for local examples
    flow normally; each rank subsequently evaluates the full global loss.
    """

    if world_size == 1:
        return representations
    gathered = [torch.empty_like(representations) for _ in range(world_size)]
    dist.all_gather(gathered, representations.contiguous())
    gathered[rank] = representations
    return torch.cat(gathered, dim=0)


def log_peak_memory(rank: int, world_size: int, device: torch.device) -> None:
    """Log the first full optimizer-step peak for every local DDP worker."""

    local_peak = torch.tensor(
        [
            torch.cuda.max_memory_allocated(device),
            torch.cuda.max_memory_reserved(device),
        ],
        dtype=torch.int64,
        device=device,
    )
    if world_size == 1:
        gathered = [local_peak]
    else:
        gathered = [torch.empty_like(local_peak) for _ in range(world_size)]
        dist.all_gather(gathered, local_peak)
    if is_main_process(rank):
        report = "; ".join(
            f"rank {index}: allocated={metrics[0].item() / 2**30:.2f} GiB, "
            f"reserved={metrics[1].item() / 2**30:.2f} GiB"
            for index, metrics in enumerate(gathered)
        )
        print(f"first-step CUDA memory peak | {report}", flush=True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # The random augmentations and cuDNN kernels need not be bit-identical across GPUs.
    torch.backends.cudnn.benchmark = True


def worker_seed(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed + worker_id)
    random.seed(seed + worker_id)


def ensure_cifar10(data_dir: Path) -> datasets.CIFAR10:
    """Serialize a first download so concurrent Slurm jobs do not corrupt it."""

    data_dir.mkdir(parents=True, exist_ok=True)
    lock_path = data_dir / ".cifar10-download.lock"
    try:
        import fcntl

        with lock_path.open("w") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            dataset = datasets.CIFAR10(root=str(data_dir), train=True, download=True)
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            return dataset
    except ImportError:
        return datasets.CIFAR10(root=str(data_dir), train=True, download=True)


def lr_for_epoch(epoch: int, args: argparse.Namespace) -> float:
    scaled_base = args.learning_rate * args.batch_size / 256.0
    if epoch <= args.warmup_epochs:
        return scaled_base * epoch / args.warmup_epochs
    progress = (epoch - args.warmup_epochs) / (args.epochs - args.warmup_epochs)
    return scaled_base * 0.5 * (1.0 + math.cos(math.pi * progress))


def save_checkpoint(
    path: Path,
    model: SimCLR,
    optimizer: Optimizer,
    epoch: int,
    args: argparse.Namespace,
) -> None:
    payload = {
        "epoch": epoch,
        "model": model.state_dict(),
        "encoder": model.encoder.state_dict(),
        "optimizer": optimizer.state_dict(),
        "args": vars(args),
        "format": "simclr-b9-v1",
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if args.batch_size not in {256, 512, 1024, 2048, 4096}:
        raise ValueError("B.7 sweep batch size must be 256, 512, 1024, 2048, or 4096")
    if args.learning_rate not in {0.5, 1.0, 1.5}:
        raise ValueError("B.7 sweep learning rate must be 0.5, 1.0, or 1.5")
    if args.temperature != 0.5:
        raise ValueError("B.7 sweep fixes temperature at 0.5")
    if args.epochs <= args.warmup_epochs:
        raise ValueError("epochs must exceed warmup_epochs")
    if args.checkpoint_every <= 0:
        raise ValueError("checkpoint_every must be positive")


def main() -> None:
    args = parse_args()
    validate_args(args)
    if not torch.cuda.is_available():
        raise RuntimeError("SimCLR B.9 pretraining requires a CUDA GPU")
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
    model: nn.Module = SimCLR().to(device)
    if world_size > 1:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DDP(model, device_ids=[local_rank], output_device=local_rank)
    model_without_ddp = unwrap_model(model)
    optimizer = LARS(model.parameters(), lr=0.0, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=not args.no_amp)
    start_epoch = 1
    latest = args.output_dir / "latest.pt"
    if args.resume:
        if not latest.exists():
            raise FileNotFoundError(f"--resume requested, but {latest} does not exist")
        state = torch.load(latest, map_location="cpu", weights_only=False)
        previous = state["args"]
        fixed = ("batch_size", "learning_rate", "epochs", "temperature", "weight_decay", "warmup_epochs")
        changed = [key for key in fixed if previous.get(key) != getattr(args, key)]
        if changed:
            raise ValueError(f"refusing to resume with changed settings: {changed}")
        model_without_ddp.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = int(state["epoch"]) + 1

    if is_main_process(rank):
        print(
            "SimCLR B.9 pretraining | "
            f"GPU={torch.cuda.get_device_name(device)} | global_batch={args.batch_size} | "
            f"local_batch={local_batch_size} | world_size={world_size} | "
            f"base_lr={args.learning_rate} | tau={args.temperature} | "
            f"epochs={args.epochs} | start={start_epoch}",
            flush=True,
        )
    torch.cuda.reset_peak_memory_stats(device)
    peak_memory_logged = False
    for epoch in range(start_epoch, args.epochs + 1):
        started = time.perf_counter()
        learning_rate = lr_for_epoch(epoch, args)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        if sampler is not None:
            sampler.set_epoch(epoch)
        model.train()
        total_loss = 0.0
        for view_one, view_two in loader:
            view_one = view_one.to(device, non_blocking=True)
            view_two = view_two.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            context = torch.amp.autocast("cuda", enabled=not args.no_amp)
            with context:
                z1, z2 = model(view_one, view_two)
                global_z1 = all_gather_with_local_grad(z1, rank, world_size)
                global_z2 = all_gather_with_local_grad(z2, rank, world_size)
                loss = nt_xent(global_z1, global_z2, args.temperature)
            # Each rank evaluates the complete global loss but differentiates
            # only its local representations.  DDP averages gradients, hence
            # this factor restores the exact global-batch gradient scale.
            scaler.scale(loss * world_size).backward()
            scaler.unscale_(optimizer)
            scaler.step(optimizer)
            scaler.update()
            if not peak_memory_logged:
                log_peak_memory(rank, world_size, device)
                peak_memory_logged = True
            if is_main_process(rank):
                total_loss += loss.detach().item()
        elapsed = time.perf_counter() - started
        if is_main_process(rank):
            print(
                f"epoch {epoch:4d} | loss {total_loss / len(loader):.5f} | "
                f"lr {learning_rate:.6f} | {elapsed:.1f}s",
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
