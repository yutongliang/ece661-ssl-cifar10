#!/usr/bin/env python3
"""Figures for the ResNet-50 comparison (see docs/RotNet.md, items F1-F4).

F1  r50_figure_b7       Linear-eval top-1 vs pretraining epoch, one bar per batch
                        size, one panel per method (SimCLR Figure B.7 format).
F2  r50_label_fraction  Fine-tune test top-1 vs label fraction, one line per
                        method, one panel per batch size (SimCLR Table 7 as a plot).
F3  r50_rotnet_pretext  RotNet rotation test top-1 (pretext) and class linear-eval
                        top-1 over pretraining, stacked panels sharing the epoch axis.
F4  r50_probe_diagnostic SGD linear eval vs converged L-BFGS probes on standardized
                        layer4 and layer3 features, per checkpoint (results/r50/diagnostics).
F5  r50_linear_methods  Linear-eval top-1 vs pretraining epoch, one line per method,
                        one panel per batch size (cross-method view of F1).

Figures 1-3 of the main report are drawn by docs/report/scripts/figures.py.

SimCLR, SimSiam and supervised rows are read from results/r50/pengyu/. F2 and F5 take
RotNet from results/r50/shared_protocol/ (the same downstream scripts as the other
methods); F1, F3 and F4 use the RotNet-pipeline CSVs in results/r50/, and F4 also draws
the shared-protocol linear evaluation.

Methods appear only when their rows exist in the CSVs, so the same script adds
SimCLR, SimSiam and the supervised baseline once their results are merged.

    python scripts/plot_r50.py [--results results/r50] [--out-dir results/r50/figures]
"""
import argparse
import csv
import glob
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_RESULTS = os.path.join(ROOT, "results", "r50")
BATCHES = [256, 1024]
EPOCHS = list(range(100, 1001, 100))
FRACTIONS = [0.01, 0.03, 0.05, 0.1]
METHODS = ["rotnet", "simclr", "simsiam"]
NAMES = {"rotnet": "RotNet", "simclr": "SimCLR", "simsiam": "SimSiam",
         "supervised": "Supervised (from scratch)"}
# Batch size: two steps of the blue ramp used by the ResNet-20 Figure B.7.
BATCH_COLORS = {256: "#5598e7", 1024: "#1c5cab"}
BATCH_MARKERS = {256: "o", 1024: "s"}
# Method identity: fixed categorical slots; the supervised baseline is a neutral reference.
METHOD_COLORS = {"rotnet": "#257de0", "simclr": "#f47230", "simsiam": "#00b894",
                 "supervised": "#52514e"}
METHOD_MARKERS = {"rotnet": "o", "simclr": "s", "simsiam": "^", "supervised": "D"}
SURFACE, INK, INK_2, MUTED, GRID, AXIS = ("#ffffff", "#0b0b0b", "#52514e", "#898781",
                                          "#e1e0d9", "#c3c2b7")


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def load_linear(*paths):
    acc, random_init = {}, None
    for row in (r for path in paths for r in read_csv(path)):
        if row["method"] == "random_init":
            random_init = float(row["test_top1"]) * 100
            continue
        epoch = int(re.search(r"epoch(\d+)", row["run"]).group(1))
        acc[row["method"], int(row["batch_size"]), epoch] = float(row["test_top1"]) * 100
    return acc, random_init


def load_finetune(*paths):
    return {(row["method"], int(row["batch_size"]), float(row["label_fraction"])):
            float(row["test_top1"]) * 100 for path in paths for row in read_csv(path)}


def load_pretext(log_dir):
    """Rotation test top-1 per logged epoch, keyed by batch size, from the Slurm logs."""
    curves = {}
    for path in sorted(glob.glob(os.path.join(log_dir, "*.out"))):
        text = open(path).read()
        batch = 256 if "195 steps/epoch" in text else 1024 if "48 steps/epoch" in text else None
        if batch is None:
            continue
        points = {int(e): float(a) * 100 for e, a in
                  re.findall(r"^epoch +(\d+) \|.*test rotation acc ([0-9.]+)", text, re.M)}
        curves[batch] = sorted(points.items())
    return curves


def setup_axes(ax):
    ax.set_facecolor(SURFACE)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(length=0)


def save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("png", "pdf"):
        path = os.path.join(out_dir, f"{name}.{ext}")
        fig.savefig(path, facecolor=SURFACE)
        print("Wrote", path)


def figure_b7(plt, acc, random_init, out_dir):
    methods = [m for m in METHODS if any(k[0] == m for k in acc)]
    fig, axes = plt.subplots(1, len(methods), figsize=(7.2 if len(methods) == 1 else 3.6 * len(methods), 3.2),
                             dpi=200, sharey=True, squeeze=False)
    group, gap, y0 = 0.8, 0.03, 20
    width = group / len(BATCHES)
    for ax, method in zip(axes[0], methods):
        setup_axes(ax)
        for i, b in enumerate(BATCHES):
            xs = [k - group / 2 + (i + 0.5) * width for k in range(len(EPOCHS))]
            ys = [acc.get((method, b, e)) for e in EPOCHS]
            ax.bar([x for x, y in zip(xs, ys) if y is not None],
                   [y - y0 for y in ys if y is not None], bottom=y0, width=width - 2 * gap,
                   color=BATCH_COLORS[b], linewidth=0, label=f"Batch {b}")
            # Direct label on each series' peak only.
            best = max((y, x) for x, y in zip(xs, ys) if y is not None)
            ax.annotate(f"{best[0]:.1f}", (best[1], best[0]), xytext=(0, 2 + 9 * i), textcoords="offset points",
                        ha="center", va="bottom", fontsize=6.5, color=INK_2)
        if random_init is not None:
            ax.axhline(random_init, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=3)
        ax.set_xlim(-0.5, len(EPOCHS) - 0.5)
        ax.set_ylim(y0, 100)
        ax.set_xticks(range(len(EPOCHS)), [str(e) if e % 200 == 0 or e == 100 else "" for e in EPOCHS])
        ax.set_xlabel("Pretraining epochs")
        if len(methods) > 1:
            ax.set_title(NAMES[method], fontsize=9, loc="left", color=INK)
    axes[0][0].set_ylabel("Linear eval top-1 (%)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, frameon=False, loc="upper left", bbox_to_anchor=(0.06, 1.0),
               fontsize=8, handlelength=1.2, columnspacing=1.2)
    note = f"ResNet-50, CIFAR-10 test. Axis starts at {y0}%"
    if random_init is not None:
        note += f". Dashed: random-init encoder {random_init:.1f}%"
    fig.text(0.98, 0.005, note, ha="right", va="bottom", fontsize=6.5, color=MUTED)
    fig.subplots_adjust(left=0.07 if len(methods) > 1 else 0.09, right=0.98, top=0.8, bottom=0.17,
                        wspace=0.06)
    save(fig, out_dir, "r50_figure_b7")


def label_fraction(plt, ft, out_dir):
    methods = [m for m in ["supervised"] + METHODS if any(k[0] == m for k in ft)]
    fig, axes = plt.subplots(1, len(BATCHES), figsize=(5.5, 1.5), dpi=300, sharey=True)
    xs = [f * 100 for f in FRACTIONS]  # numeric axis so slopes are comparable
    for ax, b in zip(axes, BATCHES):
        setup_axes(ax)
        for m in methods:
            ys = [ft.get((m, b, f)) for f in FRACTIONS]
            pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
            if not pts:
                continue
            style = (0, (4, 3)) if m == "supervised" else "-"
            ax.plot(*zip(*pts), color=METHOD_COLORS[m], linewidth=2, linestyle=style,
                    marker=METHOD_MARKERS[m], markersize=5, markeredgecolor=SURFACE,
                    markeredgewidth=1.2, label=NAMES[m])
        ax.set_xticks(xs, [f"{x:g}%" for x in xs])
        ax.set_xlim(0.3, 10.7)
        ax.set_ylim(20, 100)
        ax.set_yticks([20, 40, 60, 80, 100])
        ax.set_xlabel("Labeled training images")
        ax.set_title(f"Batch {b}", fontsize=9, loc="left", color=INK)
    axes[0].set_ylabel("Fine-tune top-1 (%)")
    if len(methods) > 1:
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=len(handles), frameon=False, loc="upper left",
                   bbox_to_anchor=(0.07, 1.02), fontsize=7)
        fig.subplots_adjust(left=0.09, right=0.99, top=0.74, bottom=0.25, wspace=0.08)
    else:
        axes[-1].text(1.0, 1.04, f"{NAMES[methods[0]]} fine-tune, ResNet-50, CIFAR-10 test",
                      transform=axes[-1].transAxes, ha="right", va="bottom", fontsize=6.5, color=MUTED)
        fig.tight_layout()
    save(fig, out_dir, "r50_label_fraction")


def pretext(plt, curves, acc, out_dir):
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.2, 4.6), dpi=200, sharex=True,
                                      gridspec_kw={"hspace": 0.25})
    for ax in (top, bottom):
        setup_axes(ax)
    for b in BATCHES:
        color = BATCH_COLORS[b]
        if b in curves:
            e, a = zip(*curves[b])
            top.plot(e, a, color=color, linewidth=2, label=f"Batch {b}")
        pts = [(e, acc[("rotnet", b, e)]) for e in EPOCHS if ("rotnet", b, e) in acc]
        if pts:
            e, a = zip(*pts)
            bottom.plot(e, a, color=color, linewidth=2, marker=BATCH_MARKERS[b], markersize=5,
                        markeredgecolor=SURFACE, markeredgewidth=1.2, label=f"Batch {b}")
            peak = max(pts, key=lambda p: p[1])
            bottom.annotate(f"peak {peak[1]:.1f} (epoch {peak[0]})", peak,
                            xytext=(0, -16 if b == 256 else 8), textcoords="offset points",
                            ha="center", fontsize=6.5, color=INK_2)
            bottom.annotate(f"{a[-1]:.1f}", (e[-1], a[-1]), xytext=(7, 4 if b == 256 else -5),
                            textcoords="offset points",
                            fontsize=6.5, color=INK_2, va="center")
    top.set_ylim(75, 100)
    for b in BATCHES:
        if b in curves:
            top.annotate(f"{curves[b][-1][1]:.1f}", curves[b][-1], xytext=(7, 4 if b == 256 else -5),
                         textcoords="offset points", fontsize=6.5, color=INK_2, va="center")
    top.set_ylabel("Rotation test top-1 (%)")
    top.set_title("Pretext task: predict the rotation (4 classes)", fontsize=9, loc="left", color=INK)
    top.legend(frameon=False, loc="lower right", fontsize=7.5, ncol=2)
    bottom.set_ylim(50, 76)
    bottom.set_ylabel("Linear eval top-1 (%)")
    bottom.set_title("Downstream: CIFAR-10 classes from frozen features (10 classes)",
                     fontsize=9, loc="left", color=INK)
    bottom.set_xlabel("Pretraining epochs")
    bottom.set_xlim(0, 1080)
    bottom.set_xticks(EPOCHS)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.93, bottom=0.1)
    save(fig, out_dir, "r50_rotnet_pretext")


# F4 probe identities (validated as a 3-slot categorical set; direct labels carry identity).
PROBES = [  # key, label, color, linestyle, marker (4 slots validated with the dataviz script)
    ("shared", "SGD, shared probe", "#f2a600", "-", "D"),
    ("sgd", "SGD, RotNet probe", "#257de0", "-", "o"),
    ("layer4", "L-BFGS, layer4", "#ee7fac", "-", "s"),
    ("layer3", "L-BFGS, layer3", "#008a17", (0, (4, 2)), "^"),
]
RUNS = {256: "rotnet_r50_b256_lr0p1_seed0", 1024: "rotnet_r50_b1024_lr0p4_seed0"}


def load_diagnostic(diag_dir, l2="0.001"):
    """L-BFGS test top-1 keyed by (batch, stage, epoch); SGD 300-epoch-cap points by (batch, epoch)."""
    lbfgs = {}
    for row in read_csv(os.path.join(diag_dir, "lbfgs.csv")):
        if row["l2"] != l2:
            continue
        batch = next(b for b, run in RUNS.items() if f"/{run}/" in row["checkpoint"])
        epoch = int(re.search(r"epoch(\d+)", row["checkpoint"]).group(1))
        lbfgs[batch, row["stage"], epoch] = float(row["test_top1"]) * 100
    long_sgd = {}
    for path in glob.glob(os.path.join(diag_dir, "sgd300", "*", "epoch*", "result.json")):
        res = json.load(open(path))
        epoch = int(re.search(r"epoch(\d+)", path).group(1))
        long_sgd[int(res["batch_size"]), epoch] = res["test_top1"] * 100
    return lbfgs, long_sgd


def diagnostic(plt, acc, lbfgs, long_sgd, out_dir, shared=None):
    if not lbfgs:
        return
    fig, axes = plt.subplots(1, len(BATCHES), figsize=(5.5, 1.6), dpi=300, sharey=True)
    for ax, b in zip(axes, BATCHES):
        setup_axes(ax)
        shared = shared or {}
        series = {"shared": [(e, shared.get(("rotnet", b, e))) for e in EPOCHS],
                  "sgd": [(e, acc.get(("rotnet", b, e))) for e in EPOCHS],
                  "layer4": [(e, lbfgs.get((b, "layer4", e))) for e in EPOCHS],
                  "layer3": [(e, lbfgs.get((b, "layer3", e))) for e in EPOCHS]}
        for key, label, color, style, marker in PROBES:
            pts = [(e, y) for e, y in series[key] if y is not None]
            if not pts:
                continue
            ax.plot(*zip(*pts), color=color, linewidth=2, linestyle=style, marker=marker,
                    markersize=4.5, markeredgecolor=SURFACE, markeredgewidth=1, label=label)
            ax.annotate(f"{pts[-1][1]:.1f}", pts[-1], xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=6.5, color=INK_2)
        ext = sorted((e, y) for (bb, e), y in long_sgd.items() if bb == b)
        if ext:
            ax.plot(*zip(*ext), linestyle="none", marker="D", markersize=5,
                    markerfacecolor=SURFACE, markeredgecolor="#257de0", markeredgewidth=1.4,
                    label="SGD, RotNet probe, 300 epochs")
            for e, y in ext:
                ax.annotate(f"{y:.1f}", (e, y), xytext=(0, -7), textcoords="offset points",
                            ha="center", va="top", fontsize=6, color=INK_2)
        ax.set_xticks(EPOCHS, [str(e) if e % 200 == 0 else "" for e in EPOCHS])
        ax.set_xlim(60, 1090)
        ax.set_ylim(15, 95)
        ax.set_yticks([20, 40, 60, 80])
        ax.set_xlabel("Pretraining epochs")
        ax.set_title(f"Batch {b}", fontsize=9, loc="left", color=INK)
    axes[0].set_ylabel("Test top-1 (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=len(handles), frameon=False, loc="upper center", fontsize=6,
               bbox_to_anchor=(0.52, 1.02), handlelength=1.6, columnspacing=0.9, handletextpad=0.4)
    fig.subplots_adjust(left=0.09, right=0.95, top=0.78, bottom=0.23, wspace=0.08)
    save(fig, out_dir, "r50_probe_diagnostic")


def linear_methods(plt, acc, random_init, out_dir):
    methods = [m for m in METHODS if any(k[0] == m for k in acc)]
    if len(methods) < 2:
        return
    fig, axes = plt.subplots(1, len(BATCHES), figsize=(7.2, 3.3), dpi=200, sharey=True)
    for ax, b in zip(axes, BATCHES):
        setup_axes(ax)
        for m in methods:
            pts = [(e, acc[m, b, e]) for e in EPOCHS if (m, b, e) in acc]
            if not pts:
                continue
            ax.plot(*zip(*pts), color=METHOD_COLORS[m], linewidth=2, marker=METHOD_MARKERS[m],
                    markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.2, label=NAMES[m])
            ax.annotate(f"{pts[-1][1]:.1f}", pts[-1], xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=6.5, color=INK_2)
        if random_init is not None and b == 256:
            ax.axhline(random_init, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
            ax.annotate(f"random-init encoder {random_init:.1f}", (1000, random_init),
                        xytext=(0, 4), textcoords="offset points", ha="right", fontsize=6.5, color=MUTED)
        ax.set_xticks(EPOCHS, [str(e) if e % 200 == 0 or e == 100 else "" for e in EPOCHS])
        ax.set_xlim(60, 1090)
        ax.set_ylim(20, 100)
        ax.set_xlabel("Pretraining epochs")
        ax.set_title(f"Batch {b}", fontsize=9, loc="left", color=INK)
    axes[0].set_ylabel("Linear eval top-1 (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=len(handles), frameon=False, loc="upper left", fontsize=7.5,
               bbox_to_anchor=(0.07, 1.0))
    fig.text(0.97, 0.005, "ResNet-50, frozen encoder + linear classifier on all CIFAR-10 labels, test top-1",
             ha="right", va="bottom", fontsize=6.5, color=MUTED)
    fig.subplots_adjust(left=0.08, right=0.95, top=0.84, bottom=0.17, wspace=0.08)
    save(fig, out_dir, "r50_linear_methods")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()
    out_dir = args.out_dir or os.path.join(args.results, "figures")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8.5, "axes.labelcolor": INK_2, "xtick.color": MUTED,
                         "ytick.color": MUTED, "text.color": INK, "figure.facecolor": SURFACE,
                         "pdf.fonttype": 42})

    team = os.path.join(args.results, "pengyu")
    shared = os.path.join(args.results, "shared_protocol")
    # RotNet pipeline (F1, F3, F4) and shared protocol (F2, F5; every method scored alike).
    acc, random_init = load_linear(os.path.join(args.results, "linear.csv"),
                                   os.path.join(team, "linear.csv"))
    acc_shared, _ = load_linear(os.path.join(shared, "linear.csv"), os.path.join(team, "linear.csv"))
    ft_shared = load_finetune(os.path.join(shared, "finetune.csv"), os.path.join(team, "finetune.csv"))
    figure_b7(plt, acc, random_init, out_dir)
    label_fraction(plt, ft_shared, out_dir)
    linear_methods(plt, acc_shared, None, out_dir)
    pretext(plt, load_pretext(os.path.join(args.results, "pretrain")), acc, out_dir)
    diagnostic(plt, acc, *load_diagnostic(os.path.join(args.results, "diagnostics")), out_dir,
               shared=acc_shared)


if __name__ == "__main__":
    main()
