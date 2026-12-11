#!/usr/bin/env python3
"""What does each encoder do with rotation? Frozen-feature analysis of SSL checkpoints.

For every checkpoint (shared format: SimCLR, RotCLR or converted RotNet):

1. Invariance: cosine similarity between an upright test image's features and those of
   its 90/180/270-degree copies. Features are centered on the upright training mean
   first, because ReLU features are all non-negative and unrelated images already have
   a high raw cosine. The similarity of unrelated images is reported as the reference.
2. Angle probe: 4-way logistic regression predicting the rotation from the features
   (chance 25%). Fitted on rotated training images, scored on rotated test images.
3. Class probe: 10-way logistic regression on upright training images, scored on test
   images at each angle. Test predictions are saved for the per-class analysis.
4. --recalibrate-bn also repeats everything after re-estimating the BatchNorm statistics
   on upright SimCLR views. RotCLR's running statistics mix upright and rotated batches,
   so this separates the learned weights from those statistics.

Probes are full-batch L-BFGS on standardized features, as in probe_diagnostic.py. Each
encoder gets the pixels it was pretrained on: normalized for RotNet, raw for the rest.

    python scripts/rotation_analysis.py --out-dir results/r50/rotation \
        rotnet_e1000=checkpoints/.../epoch_1000.pt rotclr_e1000=checkpoints/.../epoch_1000.pt
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "SimCLR_SimSiam" / "SimCLR"))
import pretrain_b9 as b9  # noqa: E402
from cifar_ssl import data as rotnet_data  # noqa: E402

NORMALIZED_FORMATS = {"rotnet-r50-v1"}
RAW_FORMATS = {"simclr-b9-v1", "simsiam-cifar-v1"}
ANGLES = (0, 90, 180, 270)


def load(path, device):
    state = torch.load(path, map_location="cpu", weights_only=False)
    fmt = state.get("format")
    if fmt not in NORMALIZED_FORMATS | RAW_FORMATS:
        raise ValueError(f"{path}: unsupported format {fmt}")
    encoder = b9.cifar_resnet50()
    encoder.load_state_dict(state["encoder"], strict=True)
    return encoder.to(device).eval(), fmt, int(state["epoch"])


def preprocess(x, fmt):
    """uint8 NCHW -> the float pixels this encoder was pretrained on."""
    x = x.float() / 255
    if fmt in NORMALIZED_FORMATS:
        mean = torch.tensor(rotnet_data.CIFAR10_MEAN, device=x.device).view(1, 3, 1, 1)
        std = torch.tensor(rotnet_data.CIFAR10_STD, device=x.device).view(1, 3, 1, 1)
        x = (x - mean) / std
    return x


@torch.no_grad()
def extract(encoder, images, fmt, device, k=0, batch_size=500):
    """Pooled 2048-d features of every image rotated by k x 90 degrees."""
    out = []
    for batch in images.split(batch_size):
        x = torch.rot90(preprocess(batch.to(device), fmt), k, dims=(2, 3))
        out.append(encoder(x).float())
    return torch.cat(out)


def fit_logistic(x, y, classes, l2=1e-3, max_iter=1000):
    """Same objective and solver settings as probe_diagnostic.py, returning the weights."""
    w = torch.zeros(x.size(1), classes, device=x.device, requires_grad=True)
    b = torch.zeros(classes, device=x.device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=max_iter, history_size=50,
                            tolerance_grad=1e-6, tolerance_change=1e-9,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(x @ w + b, y) + 0.5 * l2 * (w * w).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), b.detach()


def recalibrate_bn(encoder, dataset, fmt, batch_size=256, workers=8, seed=0):
    """Replace BatchNorm running statistics by their average over upright SimCLR views."""
    if fmt not in RAW_FORMATS:
        raise ValueError("recalibration uses SimCLR views, which RotNet was not trained on")
    device = next(encoder.parameters()).device
    bns = [m for m in encoder.modules() if isinstance(m, nn.BatchNorm2d)]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # cumulative average over all batches
        m.train()
    dataset.transform = b9.TwoViews().view
    generator = torch.Generator().manual_seed(seed)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True,
                                         drop_last=True, num_workers=workers,
                                         generator=generator)
    with torch.no_grad():
        for x, _ in loader:
            encoder(x.to(device))
    dataset.transform = None
    encoder.eval()


def analyse(encoder, fmt, images, device, angle_train):
    x_train, y_train, x_test, y_test = images
    train = extract(encoder, x_train, fmt, device)
    test = [extract(encoder, x_test, fmt, device, k) for k in range(4)]
    mean, std = train.mean(0), train.std(0).clamp_min(1e-6)

    # 1. Invariance, and the same quantity for unrelated upright images (shifted by one).
    unit = [F.normalize(t - mean, dim=1) for t in test]
    cosine = {str(a): (unit[0] * unit[k]).sum(1).mean().item() for k, a in enumerate(ANGLES) if k}
    unrelated = (unit[0] * unit[0].roll(1, 0)).sum(1).mean().item()

    # 2. Angle probe on the first `angle_train` training images, all four rotations each.
    feats = torch.cat([extract(encoder, x_train[:angle_train], fmt, device, k) for k in range(4)])
    angle = torch.arange(4, device=device).repeat_interleave(angle_train)
    a_mean, a_std = feats.mean(0), feats.std(0).clamp_min(1e-6)
    w, b = fit_logistic((feats - a_mean) / a_std, angle, 4)
    angle_acc = {str(a): (((test[k] - a_mean) / a_std @ w + b).argmax(1) == k).float().mean().item()
                 for k, a in enumerate(ANGLES)}
    del feats

    # 3. Class probe fitted on upright images only.
    w, b = fit_logistic((train - mean) / std, y_train, 10)
    train_acc = (((train - mean) / std @ w + b).argmax(1) == y_train).float().mean().item()
    pred = torch.stack([((t - mean) / std @ w + b).argmax(1) for t in test])
    hit = pred == y_test
    per_class = {str(a): [hit[k][y_test == c].float().mean().item() for c in range(10)]
                 for k, a in enumerate(ANGLES)}
    summary = {
        "cosine_to_upright": cosine,
        "cosine_unrelated": unrelated,
        "angle_probe_top1": sum(angle_acc.values()) / 4,
        "angle_probe_by_angle": angle_acc,
        "class_train_top1": train_acc,
        "class_top1_by_angle": {str(a): hit[k].float().mean().item() for k, a in enumerate(ANGLES)},
        "class_top1_per_class": per_class,
    }
    return summary, pred.cpu().numpy().astype(np.uint8)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", nargs="+", metavar="NAME=PATH")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--recalibrate-bn", action="store_true")
    p.add_argument("--angle-train", type=int, default=10000)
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
        encoder, fmt, epoch = load(path, device)
        variants = [""]
        if args.recalibrate_bn and fmt in RAW_FORMATS:
            variants.append("_bnrecal")
        for suffix in variants:
            out = args.out_dir / f"{name}{suffix}.json"
            if out.exists():
                print("Skip (done):", out)
                continue
            t0 = time.time()
            if suffix:
                recalibrate_bn(encoder, train_set, fmt)
            summary, pred = analyse(encoder, fmt, images, device, args.angle_train)
            np.savez_compressed(out.with_suffix(".npz"), predictions=pred,
                                labels=images[3].cpu().numpy().astype(np.uint8))
            record = {"name": name, "checkpoint": os.path.abspath(path), "format": fmt,
                      "epoch": epoch, "bn_recalibrated": bool(suffix), **summary}
            tmp = out.with_suffix(".tmp")
            tmp.write_text(json.dumps(record, indent=2))
            os.replace(tmp, out)
            short = {k: v for k, v in summary.items() if k != "class_top1_per_class"}
            print(f"{name}{suffix} (epoch {epoch}, {time.time() - t0:.0f}s): {json.dumps(short)}",
                  flush=True)


if __name__ == "__main__":
    main()
