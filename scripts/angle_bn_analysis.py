#!/usr/bin/env python3
"""Does RotCLR keep both accuracies when batch norm matches the rotation of the input?

RotCLR sends each view through the encoder in its own forward pass, so during training
every BatchNorm batch holds a single rotation angle. The running statistics used at test
time average over all angles. This script keeps the weights fixed and re-estimates the
statistics four times, once per angle s, on SimCLR views rotated by s.

The class probe is fitted once, on upright training images with upright statistics, as in
rotation_analysis.py --recalibrate-bn. It is then scored on test images at each angle k:

* grid[s][k]: statistics from angle s, test images at angle k
* matched:    s = k. The angle of the test image is assumed to be known.
* selected:   no angle given. For each image, use the statistics under which the class
              probe is most confident (largest softmax probability).

    python scripts/angle_bn_analysis.py --out-dir results/r50/angle_bn \
        rotclr_e1000=checkpoints/.../epoch_1000.pt simclr_e1000=checkpoints/.../epoch_1000.pt
"""
import argparse
import json
import os
import time
from pathlib import Path

import torch
from torchvision import datasets

from rotation_analysis import ANGLES, RAW_FORMATS, extract, fit_logistic, load, recalibrate_bn


def analyse(path, train_set, images, device):
    x_train, y_train, x_test, y_test = images
    probs = torch.empty(4, 4, len(y_test), 10, device=device)  # [statistics s, test angle k]
    for s in range(4):
        encoder, fmt, epoch = load(path, device)
        if fmt not in RAW_FORMATS:
            raise ValueError(f"{path}: needs an encoder trained on SimCLR views, got {fmt}")
        # Rotate the views right before the encoder, as rotate_extra_views does in training.
        hook = encoder.register_forward_pre_hook(
            lambda _, args, s=s: (torch.rot90(args[0], s, dims=(2, 3)),))
        recalibrate_bn(encoder, train_set, fmt)
        hook.remove()
        if s == 0:
            train = extract(encoder, x_train, fmt, device)
            mean, std = train.mean(0), train.std(0).clamp_min(1e-6)
            w, b = fit_logistic((train - mean) / std, y_train, 10)
            del train
        for k in range(4):
            feats = extract(encoder, x_test, fmt, device, k)
            probs[s, k] = ((feats - mean) / std @ w + b).softmax(1)

    confidence, pred = probs.max(-1)                       # [s, k, image]
    hit = (pred == y_test).float()
    best = confidence.argmax(0)                            # [k, image]
    selected = hit.gather(0, best[None])[0].mean(1)
    chosen = [[(best[k] == s).float().mean().item() for s in range(4)] for k in range(4)]
    matched = [hit[k, k].mean().item() for k in range(4)]
    name = lambda values: {str(a): float(v) for a, v in zip(ANGLES, values)}  # noqa: E731
    return epoch, fmt, {
        "grid": {str(a): name(hit[s].mean(1)) for s, a in enumerate(ANGLES)},
        "matched": name(matched),
        "matched_rotated_mean": sum(matched[1:]) / 3,
        "upright_stats_rotated_mean": hit[0, 1:].mean().item(),
        "selected": name(selected),
        "selected_rotated_mean": selected[1:].mean().item(),
        "selected_statistics_by_test_angle": {str(a): name(c) for a, c in zip(ANGLES, chosen)},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", nargs="+", metavar="NAME=PATH")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--data-dir", default="data")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_set = datasets.CIFAR10(args.data_dir, train=True)
    test_set = datasets.CIFAR10(args.data_dir, train=False)
    to_nchw = lambda d: torch.from_numpy(d.data).permute(0, 3, 1, 2)  # noqa: E731
    images = (to_nchw(train_set), torch.tensor(train_set.targets, device=device),
              to_nchw(test_set), torch.tensor(test_set.targets, device=device))

    for item in args.checkpoints:
        name, _, path = item.partition("=")
        if not path:
            raise ValueError(f"expected NAME=PATH, got {item}")
        out = args.out_dir / f"{name}.json"
        if out.exists():
            print("Skip (done):", out)
            continue
        t0 = time.time()
        epoch, fmt, summary = analyse(path, train_set, images, device)
        record = {"name": name, "checkpoint": os.path.abspath(path), "format": fmt,
                  "epoch": epoch, **summary}
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=2))
        os.replace(tmp, out)
        print(f"{name} (epoch {epoch}, {time.time() - t0:.0f}s): {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
