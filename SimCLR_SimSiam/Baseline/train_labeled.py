#!/usr/bin/env python3
"""Train a CIFAR-10 supervised baseline or fine-tune an SSL encoder.

The loss is standard softmax cross-entropy (``nn.CrossEntropyLoss`` takes raw
logits).  The optional ``--init-checkpoint`` loads the frozen-evaluation
encoder from a final SimCLR or SimSiam checkpoint, then trains *all* encoder
and classifier parameters.  Without that flag, the same adjusted ResNet-50 is
trained from random initialization as the supervised baseline.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode


SIMCLR_SOURCE_DIR = Path(__file__).resolve().parents[1] / "SimCLR"
if str(SIMCLR_SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SIMCLR_SOURCE_DIR))

from pretrain_b9 import cifar_resnet50, worker_seed


# rotnet-r50-v1: RotNet encoders converted by scripts/rotnet_to_simclr_format.py.
SUPPORTED_SSL_FORMATS = {"simclr-b9-v1", "simsiam-cifar-v1", "rotnet-r50-v1"}


class CIFARClassifier(nn.Module):
    """The shared adjusted ResNet-50 encoder plus a new 10-way classifier."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = cifar_resnet50()
        self.classifier = nn.Linear(2048, 10)
        # Match the SimCLR fine-tuning convention for a newly attached logits layer.
        nn.init.zeros_(self.classifier.weight)
        nn.init.zeros_(self.classifier.bias)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encoder(images))


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def train_transform() -> transforms.Compose:
    # SimCLR Appendix B.5 supervised fine-tuning uses crop/resize + flip only.
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(
                32,
                scale=(0.08, 1.0),
                ratio=(3.0 / 4.0, 4.0 / 3.0),
                interpolation=InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--label-percent", choices=("1", "3", "5", "10"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--batch-size", type=int, required=True)
    # Draft, paper-aligned fine-tuning defaults.  They remain CLI-configurable
    # before any low-label jobs are submitted.
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--base-learning-rate", type=float, default=0.05)
    parser.add_argument(
        "--warmup-epochs",
        type=int,
        default=0,
        help="Linear warm-up duration before cosine decay; zero preserves the original schedule.",
    )
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    return parser.parse_args()


def load_indices(manifest_path: Path, label_percent: str) -> list[int]:
    with manifest_path.open() as stream:
        manifest = json.load(stream)
    if manifest.get("format") != "cifar10-stratified-nested-v1":
        raise ValueError("unsupported label-split manifest")
    subset = manifest.get("fractions", {}).get(label_percent)
    if subset is None:
        raise ValueError(f"manifest has no {label_percent}% subset")
    indices = subset.get("indices")
    expected = 50_000 * int(label_percent) // 100
    if not isinstance(indices, list) or len(indices) != expected:
        raise ValueError(f"invalid {label_percent}% subset in manifest")
    return [int(index) for index in indices]


def load_ssl_encoder(model: CIFARClassifier, checkpoint_path: Path) -> dict:
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if state.get("format") not in SUPPORTED_SSL_FORMATS:
        raise ValueError(f"unsupported SSL checkpoint format: {state.get('format')!r}")
    model.encoder.load_state_dict(state["encoder"])
    return state


def save_checkpoint(
    path: Path,
    model: CIFARClassifier,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    args: argparse.Namespace,
    initialization: str,
) -> None:
    payload = {
        "format": "cifar10-low-label-v1",
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "args": vars(args),
        "initialization": initialization,
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


@torch.no_grad()
def evaluate(model: CIFARClassifier, loader: DataLoader, device: torch.device) -> tuple[int, int]:
    model.eval()
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        correct += int((model(images).argmax(dim=1) == labels).sum())
        total += labels.numel()
    return correct, total


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("labeled CIFAR-10 training requires a CUDA GPU")
    if args.epochs <= 0 or args.checkpoint_every <= 0 or args.log_every <= 0:
        raise ValueError("epochs, checkpoint interval, and log interval must be positive")
    if args.warmup_epochs < 0 or args.warmup_epochs >= args.epochs:
        raise ValueError("warmup epochs must be non-negative and fewer than total epochs")
    if args.base_learning_rate <= 0 or args.momentum <= 0:
        raise ValueError("learning rate and momentum must be positive")
    seed_everything(args.seed)
    device = torch.device("cuda")
    indices = load_indices(args.split_manifest, args.label_percent)
    if args.batch_size > len(indices):
        raise ValueError(
            f"batch size {args.batch_size} exceeds the {len(indices)} examples in the "
            f"{args.label_percent}% subset; do not duplicate examples to fill a batch"
        )

    train_set = datasets.CIFAR10(
        root=str(args.data_dir), train=True, download=False, transform=train_transform()
    )
    test_set = datasets.CIFAR10(
        root=str(args.data_dir), train=False, download=False, transform=transforms.ToTensor()
    )
    loader_kwargs = dict(
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        worker_init_fn=worker_seed,
    )
    train_loader = DataLoader(
        Subset(train_set, indices),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        **loader_kwargs,
    )
    test_loader = DataLoader(test_set, batch_size=256, shuffle=False, drop_last=False, **loader_kwargs)

    model = CIFARClassifier().to(device)
    initialization = "random"
    pretraining_metadata: dict[str, object] | None = None
    if args.init_checkpoint:
        pretraining_metadata = load_ssl_encoder(model, args.init_checkpoint)
        initialization = "ssl_finetune"
    initial_lr = args.base_learning_rate * args.batch_size / 256.0
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=initial_lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
        nesterov=True,
    )
    if args.warmup_epochs:
        # Start at peak_lr / warmup_epochs, linearly reach peak_lr, then decay
        # from that peak with cosine annealing.  The zero-warm-up path below
        # is intentionally unchanged from the original completed baselines.
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=1.0 / args.warmup_epochs,
            end_factor=1.0,
            total_iters=args.warmup_epochs,
        )
        cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs - args.warmup_epochs
        )
        scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[args.warmup_epochs],
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=not args.no_amp)
    criterion = nn.CrossEntropyLoss()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "config.json").open("w") as stream:
        json.dump(vars(args) | {"data_dir": str(args.data_dir)}, stream, indent=2, default=str)

    start_epoch = 1
    latest = args.output_dir / "latest.pt"
    history_path = args.output_dir / "history.jsonl"
    if args.resume:
        if not latest.exists():
            raise FileNotFoundError(f"--resume requested, but {latest} does not exist")
        state = torch.load(latest, map_location="cpu", weights_only=False)
        if state.get("format") != "cifar10-low-label-v1":
            raise ValueError("latest checkpoint is not a compatible low-label checkpoint")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = int(state["epoch"]) + 1
        if state["initialization"] != initialization:
            raise ValueError("refusing to resume with a different initialization type")

    print(
        f"CIFAR-10 labeled training | init={initialization} | labels={len(indices)} | "
        f"batch={args.batch_size} | initial_lr={initial_lr:.6f} | epochs={args.epochs} | "
        f"warmup_epochs={args.warmup_epochs} | start_epoch={start_epoch}",
        flush=True,
    )
    with history_path.open("a") as history_stream:
        for epoch in range(start_epoch, args.epochs + 1):
            model.train()
            total_loss = 0.0
            correct = 0
            total = 0
            for images, labels in train_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=not args.no_amp):
                    logits = model(images)
                    loss = criterion(logits, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total_loss += loss.detach().item() * labels.numel()
                correct += int((logits.detach().argmax(dim=1) == labels).sum())
                total += labels.numel()
            scheduler.step()
            entry = {
                "epoch": epoch,
                "train_loss": total_loss / total,
                "train_accuracy": correct / total,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
            history_stream.write(json.dumps(entry) + "\n")
            history_stream.flush()
            if epoch % args.log_every == 0 or epoch == args.epochs:
                print(
                    f"epoch {epoch:3d}/{args.epochs} | loss {entry['train_loss']:.5f} | "
                    f"train_acc {entry['train_accuracy']:.4%} | lr {entry['learning_rate']:.7f}",
                    flush=True,
                )
            if epoch % args.checkpoint_every == 0 or epoch == args.epochs:
                save_checkpoint(latest, model, optimizer, scheduler, epoch, args, initialization)

    correct, total = evaluate(model, test_loader, device)
    save_checkpoint(args.output_dir / "final.pt", model, optimizer, scheduler, args.epochs, args, initialization)
    result = {
        "format": "cifar10-low-label-result-v1",
        "initialization": initialization,
        "test_top1_accuracy": correct / total,
        "correct": correct,
        "total": total,
        "label_percent": int(args.label_percent),
        "num_labeled_examples": len(indices),
        "batch_size": args.batch_size,
        "initial_learning_rate": initial_lr,
        "warmup_epochs": args.warmup_epochs,
        "epochs": args.epochs,
        "seed": args.seed,
        "init_checkpoint": str(args.init_checkpoint) if args.init_checkpoint else None,
        "pretraining_format": pretraining_metadata.get("format") if pretraining_metadata else None,
    }
    temporary = args.output_dir / "result.json.tmp"
    with temporary.open("w") as stream:
        json.dump(result, stream, indent=2)
    os.replace(temporary, args.output_dir / "result.json")
    print(
        f"LOW_LABEL_TEST_TOP1_ACCURACY {result['test_top1_accuracy']:.4%} "
        f"({correct}/{total}) | wrote {args.output_dir / 'result.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
