#!/usr/bin/env python3
"""Baseline for angle_bn_analysis.py: undo the rotation of the input instead of adapting BatchNorm.

If the angle of a test image were known, rotating the image back would already give SimCLR its
upright accuracy on rotated images. Without the angle, this baseline turns each test image to all
four orientations and keeps the prediction in which the class probe is most confident, the same
selection rule that angle_bn_analysis.py applies to the four sets of statistics. The four
candidates are the same set for every test angle, so one accuracy covers upright and rotated images.

The encoder keeps its trained statistics. The probe is fitted on upright training images.

    python scripts/derotation_baseline.py --out results/r50/angle_bn/derotation.json NAME=CHECKPOINT ...
"""
import argparse
import json
from pathlib import Path

import torch
from torchvision import datasets

from rotation_analysis import extract, fit_logistic, load


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", nargs="+", metavar="NAME=PATH")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data-dir", default="data")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_set = datasets.CIFAR10(args.data_dir, train=True)
    test_set = datasets.CIFAR10(args.data_dir, train=False)
    to_nchw = lambda d: torch.from_numpy(d.data).permute(0, 3, 1, 2)  # noqa: E731
    y_train = torch.tensor(train_set.targets, device=device)
    y_test = torch.tensor(test_set.targets, device=device)

    results = {}
    for item in args.checkpoints:
        name, _, path = item.partition("=")
        encoder, fmt, epoch = load(path, device)
        train = extract(encoder, to_nchw(train_set), fmt, device)
        mean, std = train.mean(0), train.std(0).clamp_min(1e-6)
        w, b = fit_logistic((train - mean) / std, y_train, 10)
        del train
        probs = torch.stack([((extract(encoder, to_nchw(test_set), fmt, device, k) - mean) / std @ w + b)
                             .softmax(1) for k in range(4)])  # [orientation, image, class]
        confidence, pred = probs.max(-1)
        best = confidence.argmax(0)
        results[name] = {
            "epoch": epoch,
            "upright": (pred[0] == y_test).float().mean().item(),
            "selected_orientation": (pred.gather(0, best[None])[0] == y_test).float().mean().item(),
            "selected_upright_fraction": (best == 0).float().mean().item(),
            "mean_probability": (probs.mean(0).argmax(1) == y_test).float().mean().item(),
        }
        print(name, json.dumps(results[name]), flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
