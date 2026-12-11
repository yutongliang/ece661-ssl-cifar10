"""RotCLR: SimCLR with extra rotated views of each image as positives, on CIFAR-10.

Question: if the network is told that rotated copies of an image are the same image,
does it learn better features (ignore rotation, keep what the object is), or does
rotation confuse it?

Each image gives 2 + R views, all made by the report's SimCLR augmentation. The first
two stay upright (exactly SimCLR's two views); view 3 + k is rotated by (k + 1) x 90
degrees, so with R = 3 the image is seen at 0, 90, 180 and 270 degrees. One contrastive
loss treats every view of the same image as a positive and every view of another image
as a negative (NT-Xent with several positives per anchor, as in SupCon, Khosla et al.
2020, Eq. 2, with image identities instead of class labels; no class labels are used).
With R = 0 the loss is exactly SimCLR's NT-Xent.

Everything else is imported unchanged from the report's SimCLR run
(SimCLR_SimSiam/SimCLR/pretrain_b9.py): ResNet-50 and projector, LARS, the per-epoch
warm-up/cosine schedule, augmentations, fp16 with a gradient scaler, one encoder pass
per view, and the checkpoint format. Its batch-256 run is the baseline: with the same
1,000-epoch schedule, the RotCLR checkpoint at epoch e compares with SimCLR's at epoch e.

    python -m cifar_ssl.pretrain_rotclr --output-dir checkpoints/r50/rotclr_b256 \
        --batch-size 256 --learning-rate 1.5 --rot-views 3
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "SimCLR_SimSiam" / "SimCLR"))
import pretrain_b9 as b9  # noqa: E402  (the report's SimCLR implementation)

FORMAT = "simclr-b9-v1"  # accepted unchanged by the shared downstream scripts


class ViewsDataset(Dataset):
    """CIFAR-10 without labels: 2 + rot_views independent SimCLR augmentations per image."""

    def __init__(self, cifar, rot_views):
        self.cifar = cifar
        self.view = b9.TwoViews().view
        self.count = 2 + rot_views

    def __len__(self):
        return len(self.cifar)

    def __getitem__(self, index):
        image, _label = self.cifar[index]
        return [self.view(image) for _ in range(self.count)]


def rotate_extra_views(views):
    """Upright SimCLR views first, then view 2 + k rotated by (k + 1) x 90 degrees."""
    return views[:2] + [torch.rot90(v, k + 1, dims=(2, 3)) for k, v in enumerate(views[2:])]


def multi_positive_nt_xent(projections, temperature):
    """NT-Xent where every other view of the same image is a positive.

    projections: list of V tensors (N, d), view-major. For anchor a with positive set P(a),
    loss_a = -1/|P(a)| sum_{p in P(a)} log [exp(s_ap) / sum_{k != a} exp(s_ak)], i.e. SupCon
    Eq. 2 with image identities, averaged over all V x N anchors. With V = 2 this equals
    SimCLR's NT-Xent.
    """
    n, v = projections[0].size(0), len(projections)
    z = F.normalize(torch.cat(projections).float(), dim=1)
    logits = z @ z.t() / temperature
    self_mask = torch.eye(v * n, dtype=torch.bool, device=z.device)
    logits = logits.masked_fill(self_mask, float("-inf"))
    ids = torch.arange(n, device=z.device).repeat(v)
    positives = (ids[:, None] == ids[None, :]) & ~self_mask
    log_prob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    return -(log_prob.masked_fill(~positives, 0.0).sum(1) / positives.sum(1)).mean()


def train_step(model, views, optimizer, scaler, args, device, amp):
    """One update; with rot_views = 0 this is the loop body of pretrain_b9.main for one GPU."""
    views = rotate_extra_views([v.to(device, non_blocking=True) for v in views])
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", enabled=amp):
        projections = [model(v) for v in views]  # one pass per view, as pretrain_b9 does
        loss = multi_positive_nt_xent(projections, args.temperature)
    if not torch.isfinite(loss).item():
        raise FloatingPointError("Non-finite loss")
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    scaler.step(optimizer)
    scaler.update()
    return loss.item()


def save(path, model, optimizer, scaler, epoch, args, history):
    payload = {"epoch": epoch, "model": model.state_dict(), "encoder": model.encoder.state_dict(),
               "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
               "args": vars(args), "format": FORMAT, "method": "rotclr", "history": history}
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--batch-size", type=int, required=True)
    p.add_argument("--learning-rate", type=float, required=True, help="base LR (x batch/256)")
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--checkpoint-every", type=int, default=100)
    p.add_argument("--temperature", type=float, default=0.5)
    p.add_argument("--weight-decay", type=float, default=1e-6)
    p.add_argument("--warmup-epochs", type=int, default=10)
    p.add_argument("--rot-views", type=int, default=3, choices=range(0, 4),
                   help="extra views rotated by 90/180/270 degrees (0 = plain SimCLR)")
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--max-steps", type=int, default=0, help="smoke tests: stop each epoch early")
    p.add_argument("--stop-after-epoch", type=int, default=None)
    args = p.parse_args(argv)
    if args.epochs <= args.warmup_epochs:
        p.error("epochs must exceed warmup epochs")
    return args


FIXED = ("batch_size", "learning_rate", "epochs", "temperature", "weight_decay",
         "warmup_epochs", "rot_views", "seed")


def main(argv=None):
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not args.no_amp
    b9.seed_everything(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "config.json").open("w") as stream:
        json.dump(vars(args), stream, indent=2, default=str)

    loader = DataLoader(
        ViewsDataset(b9.ensure_cifar10(args.data_dir), args.rot_views), batch_size=args.batch_size,
        shuffle=True, drop_last=True, num_workers=args.num_workers,
        pin_memory=device.type == "cuda", persistent_workers=args.num_workers > 0,
        worker_init_fn=b9.worker_seed, generator=torch.Generator().manual_seed(args.seed))
    model = b9.SimCLR().to(device)
    optimizer = b9.LARS(model.parameters(), lr=0.0, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    start_epoch, history = 1, []
    latest = args.output_dir / "latest.pt"
    if args.resume:
        state = torch.load(latest, map_location="cpu", weights_only=False)
        changed = [k for k in FIXED if state["args"].get(k) != getattr(args, k)]
        if changed:
            raise ValueError(f"refusing to resume with changed settings: {changed}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start_epoch, history = state["epoch"] + 1, state["history"]

    steps = min(len(loader), args.max_steps or len(loader))
    print(f"RotCLR | device={device} | batch={args.batch_size} | views={2 + args.rot_views} "
          f"| base_lr={args.learning_rate} | tau={args.temperature} | epochs={args.epochs} "
          f"| start={start_epoch} | {steps} steps/epoch", flush=True)
    for epoch in range(start_epoch, (args.stop_after_epoch or args.epochs) + 1):
        started = time.perf_counter()
        lr = b9.lr_for_epoch(epoch, args)
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        total = 0.0
        for step, views in enumerate(loader):
            if step >= steps:
                break
            try:
                total += train_step(model, views, optimizer, scaler, args, device, amp)
            except FloatingPointError as error:
                raise FloatingPointError(f"{error} at epoch {epoch}") from None
            if epoch == start_epoch and step == 0 and device.type == "cuda":
                print(f"first-step peak memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
                      flush=True)
        record = {"epoch": epoch, "lr": lr, "loss": total / steps,
                  "seconds": time.perf_counter() - started}
        history.append(record)
        print(f"epoch {epoch:4d} | loss {record['loss']:.5f} | lr {lr:.6f} "
              f"| {record['seconds']:.1f}s", flush=True)
        save(latest, model, optimizer, scaler, epoch, args, history)
        if epoch % args.checkpoint_every == 0 or epoch == args.epochs:
            save(args.output_dir / f"epoch_{epoch:04d}.pt", model, optimizer, scaler, epoch, args,
                 history)


if __name__ == "__main__":
    main()
