#!/usr/bin/env python3
"""Convert a RotNet ResNet-50 encoder into the checkpoint format of Pengyu's scripts.

This lets SimCLR_SimSiam/Baseline/train_labeled.py (fine-tuning) and
SimCLR_SimSiam/SimCLR/linear_eval_b9.py (linear evaluation) run on RotNet
encoders unchanged, so all three methods share one downstream protocol.

Both encoders are torchvision ResNet-50 with the B.9 CIFAR stem, so only the key
names differ: ours wraps conv1/bn1 in `stem` and the four layers in `stages`.

    python scripts/rotnet_to_simclr_format.py IN.pt OUT.pt [--check]

--check rebuilds both encoders and asserts that they give the same features.
"""
import argparse
import os
import re
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FORMAT = "rotnet-r50-v1"


def convert_keys(state):
    out = {}
    for key, value in state.items():
        new = re.sub(r"^stem\.0\.", "conv1.", key)
        new = re.sub(r"^stem\.1\.", "bn1.", new)
        new = re.sub(r"^stages\.(\d)\.", lambda m: f"layer{int(m.group(1)) + 1}.", new)
        out[new] = value
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--check", action="store_true")
    args = p.parse_args()

    ckpt = torch.load(args.src, map_location="cpu", weights_only=True)
    if ckpt.get("args", {}).get("arch") != "resnet50":
        raise ValueError(f"{args.src} is not a ResNet-50 encoder")
    match = re.search(r"epoch(\d+)", os.path.basename(args.src))
    epoch = int(match.group(1)) if match else int(ckpt.get("epoch", -1))
    state = convert_keys(ckpt["encoder"])

    if args.check:
        sys.path.insert(0, ROOT)
        sys.path.insert(0, os.path.join(ROOT, "SimCLR_SimSiam", "SimCLR"))
        from cifar_ssl.models import build_encoder
        from pretrain_b9 import cifar_resnet50
        ours, theirs = build_encoder("resnet50"), cifar_resnet50()
        ours.load_state_dict(ckpt["encoder"])
        theirs.load_state_dict(state, strict=True)
        ours.eval(), theirs.eval()
        x = torch.randn(4, 3, 32, 32)
        with torch.no_grad():
            diff = (ours(x) - theirs(x)).abs().max().item()
        assert diff < 1e-4, f"features differ by {diff}"
        print(f"check ok: max feature difference {diff:.2e}")

    payload = {"format": FORMAT, "epoch": epoch, "encoder": state,
               "args": {"source": os.path.abspath(args.src), **ckpt.get("args", {})}}
    os.makedirs(os.path.dirname(os.path.abspath(args.dst)), exist_ok=True)
    tmp = f"{args.dst}.{os.getpid()}.tmp"  # unique: parallel tasks may convert the same encoder
    torch.save(payload, tmp)
    os.replace(tmp, args.dst)
    print(f"wrote {args.dst} (epoch {epoch}, {len(state)} tensors)")


if __name__ == "__main__":
    main()
