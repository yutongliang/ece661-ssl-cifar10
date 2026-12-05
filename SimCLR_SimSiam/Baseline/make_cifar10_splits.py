#!/usr/bin/env python3
"""Create the fixed, nested, class-balanced CIFAR-10 label subsets.

The manifest is the single source of truth for all supervised baselines and
all later SSL fine-tuning runs.  A fixed seed and nested subsets ensure that
the 1% subset is contained in the 3%, 5%, and 10% subsets.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from torchvision import datasets


FRACTIONS = (1, 3, 5, 10)
NUM_CLASSES = 10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists() and not args.force:
        raise FileExistsError(f"refusing to overwrite existing split manifest: {args.output}")
    dataset = datasets.CIFAR10(root=str(args.data_dir), train=True, download=False)
    labels = np.asarray(dataset.targets, dtype=np.int64)
    if labels.shape[0] != 50_000:
        raise ValueError(f"expected 50,000 CIFAR-10 training examples, found {labels.shape[0]}")
    if set(labels.tolist()) != set(range(NUM_CLASSES)):
        raise ValueError("CIFAR-10 labels are not the expected classes 0 through 9")

    rng = np.random.default_rng(args.seed)
    ordered_by_class = {
        class_id: rng.permutation(np.flatnonzero(labels == class_id)).tolist()
        for class_id in range(NUM_CLASSES)
    }
    subsets: dict[str, dict[str, object]] = {}
    for fraction in FRACTIONS:
        total = labels.shape[0] * fraction // 100
        if total % NUM_CLASSES:
            raise ValueError(f"{fraction}% does not yield an integral per-class count")
        per_class = total // NUM_CLASSES
        selected = [index for class_id in range(NUM_CLASSES) for index in ordered_by_class[class_id][:per_class]]
        # Shuffle presentation order without changing membership or nestedness.
        selected = rng.permutation(np.asarray(selected, dtype=np.int64)).tolist()
        class_counts = [int(np.sum(labels[selected] == class_id)) for class_id in range(NUM_CLASSES)]
        if class_counts != [per_class] * NUM_CLASSES:
            raise RuntimeError(f"incorrect class balance for {fraction}%: {class_counts}")
        subsets[str(fraction)] = {
            "fraction_percent": fraction,
            "num_examples": total,
            "per_class": per_class,
            "class_counts": class_counts,
            "indices": selected,
        }

    manifest = {
        "format": "cifar10-stratified-nested-v1",
        "dataset": "CIFAR-10 train",
        "dataset_size": int(labels.shape[0]),
        "num_classes": NUM_CLASSES,
        "seed": args.seed,
        "fractions": subsets,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    with temporary.open("w") as stream:
        json.dump(manifest, stream, indent=2)
    os.replace(temporary, args.output)
    print(f"Wrote {args.output}")
    for fraction in FRACTIONS:
        subset = subsets[str(fraction)]
        print(f"{fraction:2d}%: {subset['num_examples']} examples ({subset['per_class']} per class)")


if __name__ == "__main__":
    main()
