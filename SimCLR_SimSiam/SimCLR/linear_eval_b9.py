#!/usr/bin/env python3
"""Frozen-encoder linear evaluation for a project SimCLR or SimSiam checkpoint."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode

from pretrain_b9 import cifar_resnet50, ensure_cifar10, seed_everything, worker_seed


def train_transform():
    # Appendix B.6 follows B.5: crop/resize + flip, no color distortion or blur.
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(
                32,
                scale=(0.08, 1.0),
                ratio=(3.0 / 4.0, 4.0 / 3.0),
                # The official TensorFlow pipeline uses tf.image.resize_bicubic.
                interpolation=InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ]
    )


def test_transform():
    return transforms.ToTensor()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    # Match the official SimCLR CIFAR-10 single-GPU linear-evaluation example.
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("linear evaluation requires a CUDA GPU")
    seed_everything(args.seed)
    device = torch.device("cuda")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    checkpoint_formats = {
        "simclr-b9-v1": "simclr",
        "simsiam-cifar-v1": "simsiam",
        # RotNet encoders converted by scripts/rotnet_to_simclr_format.py.
        "rotnet-r50-v1": "rotnet",
    }
    pretraining_method = checkpoint_formats.get(state.get("format"))
    if pretraining_method is None:
        raise ValueError("checkpoint is not a supported SimCLR or SimSiam checkpoint")
    encoder = cifar_resnet50().to(device)
    encoder.load_state_dict(state["encoder"])
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    classifier = nn.Linear(2048, 10).to(device)
    # The official SimCLR command passes --zero_init_logits_layer=True.
    nn.init.zeros_(classifier.weight)
    nn.init.zeros_(classifier.bias)

    train_set = ensure_cifar10(args.data_dir)
    train_set.transform = train_transform()
    test_set = datasets.CIFAR10(root=str(args.data_dir), train=False, download=True, transform=test_transform())
    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        worker_init_fn=worker_seed,
    )
    train_loader = DataLoader(train_set, shuffle=True, drop_last=True, **loader_kwargs)
    test_loader = DataLoader(
        test_set,
        batch_size=args.eval_batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        worker_init_fn=worker_seed,
    )
    # Official CIFAR-10 linear evaluation: LR = 0.1 * batch_size / 256,
    # 100 epochs, no weight decay, and no encoder updates.
    learning_rate = 0.1 * args.batch_size / 256.0
    optimizer = torch.optim.SGD(classifier.parameters(), lr=learning_rate, momentum=0.9, nesterov=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()
    for epoch in range(1, args.epochs + 1):
        classifier.train()
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.no_grad():
                features = encoder(images)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(classifier(features), labels)
            loss.backward()
            optimizer.step()
        scheduler.step()
        print(f"linear epoch {epoch:3d} | loss {loss.item():.5f}", flush=True)

    classifier.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            predictions = classifier(encoder(images)).argmax(dim=1)
            correct += int((predictions == labels).sum())
            total += labels.numel()
    result = {
        "accuracy": correct / total,
        "test_top1_accuracy": correct / total,
        "correct": correct,
        "total": total,
        "pretraining_epoch": state["epoch"],
        "pretraining_method": pretraining_method,
        "pretraining_args": state["args"],
        "linear_eval": vars(args) | {"checkpoint": str(args.checkpoint), "learning_rate": learning_rate},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    with temporary.open("w") as stream:
        json.dump(result, stream, indent=2, default=str)
    os.replace(temporary, args.output)
    print(
        "FROZEN_LINEAR_TEST_TOP1_ACCURACY "
        f"{result['test_top1_accuracy']:.4%} "
        f"({correct}/{total}) | method={pretraining_method} | wrote {args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
