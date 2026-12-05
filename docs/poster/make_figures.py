#!/usr/bin/env python3
"""Poster figures at print size (48 x 27 in poster; sizes below are the placed sizes in inches).

Reads the same CSVs as scripts/plot_r50.py and writes PNG (200 dpi) and PDF into
docs/poster/figures/:

    poster_label_fraction  fine-tune top-1 vs label fraction, batch 256 and 1024
    poster_linear_epochs   linear-eval top-1 vs pretraining epoch, one line per method
    poster_probe           RotNet batch 256: SGD linear eval vs converged probes
    poster_batch_delta     change in 10%-label fine-tune accuracy, batch 256 -> 1024
    poster_method          schematic of the three pretext tasks on the shared encoder

    python docs/poster/make_figures.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import plot_r50 as r50  # noqa: E402  (data loaders, colors, markers)

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.path.join(HERE, "figures")
RES = os.path.join(ROOT, "results", "r50")
SAMPLE = os.path.join(HERE, "figures", "cifar_horse48.png")   # CIFAR-10 test image 48 (horse)
C, M, N = r50.METHOD_COLORS, r50.METHOD_MARKERS, r50.NAMES
INK, INK_2, MUTED, GRID, AXIS = r50.INK, r50.INK_2, r50.MUTED, r50.GRID, r50.AXIS
WHITE = "#ffffff"
# Print sizes: axis labels and ticks >= 20 pt at 100% scale.
TICK, LABEL, NOTE, LEG, TITLE = 22, 24, 19, 22, 24

plt.rcParams.update({"font.family": "Arial", "font.size": TICK, "axes.labelcolor": INK_2,
                     "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK,
                     "figure.facecolor": WHITE, "pdf.fonttype": 42, "axes.labelsize": LABEL,
                     "xtick.labelsize": TICK, "ytick.labelsize": TICK})


def axes_style(ax):
    ax.set_facecolor(WHITE)
    ax.yaxis.grid(True, color=GRID, linewidth=1.2)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["bottom"].set_linewidth(1.5)
    ax.tick_params(length=0, pad=8)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=200, facecolor=WHITE)
    plt.close(fig)
    print("Wrote", name)


def line(ax, xs, ys, m, **kw):
    style = (0, (4, 2.5)) if m == "supervised" else "-"
    ax.plot(xs, ys, color=C[m], linewidth=4, linestyle=style, marker=M[m], markersize=14,
            markeredgecolor=WHITE, markeredgewidth=2.5, label=N[m] if m != "supervised" else "Supervised (scratch)", **kw)


def label_fraction(ft):
    fig, axes = plt.subplots(1, 2, figsize=(17.0, 5.5), sharey=True)
    xs = [f * 100 for f in r50.FRACTIONS]  # numeric axis so slopes are comparable
    order = ["simclr", "simsiam", "rotnet", "supervised"]
    for ax, b in zip(axes, r50.BATCHES):
        axes_style(ax)
        for m in order:
            pts = [(x, ft[m, b, f]) for x, f in zip(xs, r50.FRACTIONS) if (m, b, f) in ft]
            if not pts:
                continue
            line(ax, *zip(*pts), m)
        if b == 256:  # the headline comparison, labeled where it sits
            ax.annotate(f"500 labels: {ft['simclr', 256, 0.01]:.1f}%", (1, ft["simclr", 256, 0.01]),
                        xytext=(-4, 14), textcoords="offset points", ha="left", va="bottom", fontsize=NOTE + 1,
                        color=INK, weight="bold")
            ax.annotate(f"5,000 labels: {ft['supervised', 256, 0.1]:.1f}%", (10, ft["supervised", 256, 0.1]),
                        xytext=(6, -34), textcoords="offset points", ha="right", va="top",
                        fontsize=NOTE + 1, color=INK, weight="bold")
        ax.set_xticks(xs, [f"{x:g}%" for x in xs])
        ax.set_xlim(0.4, 10.6)
        ax.set_ylim(20, 100)
        ax.set_xlabel("Labeled training images (fraction of CIFAR-10)")
        ax.set_title(f"Pretraining and fine-tuning batch {b}", fontsize=TITLE, loc="left", color=INK, pad=14)
    axes[0].set_ylabel("Test top-1 (%)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=4, frameon=False, loc="upper left", bbox_to_anchor=(0.06, 1.0),
               fontsize=LEG, handlelength=2.6, columnspacing=2.0)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.77, bottom=0.18, wspace=0.07)
    save(fig, "poster_label_fraction")


def linear_epochs(acc, random_init):
    fig, axes = plt.subplots(1, 2, figsize=(17.0, 5.6), sharey=True)
    for ax, b in zip(axes, r50.BATCHES):
        axes_style(ax)
        for m in ["simclr", "simsiam", "rotnet"]:
            pts = [(e, acc[m, b, e]) for e in r50.EPOCHS if (m, b, e) in acc]
            line(ax, *zip(*pts), m)
            ax.annotate(f"{pts[-1][1]:.1f}", pts[-1], xytext=(14, 0), textcoords="offset points",
                        va="center", fontsize=NOTE, color=INK_2)
            if m == "rotnet":
                peak = max(pts, key=lambda p: p[1])
                ax.annotate(f"peak {peak[1]:.1f}", peak, xytext=(0, 16), textcoords="offset points",
                            ha="center", fontsize=NOTE, color=INK_2)
        if random_init is not None and b == 256:  # control was run at batch 256 only
            ax.axhline(random_init, color=MUTED, linewidth=2, linestyle=(0, (4, 3)))
            ax.annotate(f"random-init encoder {random_init:.1f}", (1000, random_init), xytext=(0, 8),
                        textcoords="offset points", ha="right", fontsize=NOTE, color=MUTED)
        ax.set_xticks([100, 200, 400, 600, 800, 1000])
        ax.set_xlim(60, 1110)
        ax.set_ylim(20, 100)
        ax.set_xlabel("Pretraining epochs")
        ax.set_title(f"Batch {b}", fontsize=TITLE, loc="left", color=INK, pad=14)
    axes[0].set_ylabel("Linear eval top-1 (%)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=3, frameon=False, loc="upper left", bbox_to_anchor=(0.06, 1.0),
               fontsize=LEG, handlelength=2.6, columnspacing=2.0)
    fig.subplots_adjust(left=0.075, right=0.955, top=0.79, bottom=0.17, wspace=0.07)
    save(fig, "poster_linear_epochs")


def probe(acc):
    lbfgs, long_sgd = r50.load_diagnostic(os.path.join(RES, "diagnostics"))
    b = 256
    series = [
        ("L-BFGS, standardized, layer3", "#008a17", (0, (5, 2.5)), "^", [(e, lbfgs.get((b, "layer3", e))) for e in r50.EPOCHS]),
        ("L-BFGS, standardized, layer4", "#ee7fac", "-", "s", [(e, lbfgs.get((b, "layer4", e))) for e in r50.EPOCHS]),
        ("SGD (shared recipe), layer4", C["rotnet"], "-", "o",
         [(e, acc.get(("rotnet", b, e))) for e in r50.EPOCHS]),
    ]
    fig, ax = plt.subplots(figsize=(13.4, 6.6))
    axes_style(ax)
    for label, color, style, marker, pts in series:
        pts = [(e, y) for e, y in pts if y is not None]
        ax.plot(*zip(*pts), color=color, linewidth=4, linestyle=style, marker=marker, markersize=13,
                markeredgecolor=WHITE, markeredgewidth=2.5, label=label)
        ax.annotate(f"{pts[-1][1]:.1f}", pts[-1], xytext=(14, 0), textcoords="offset points",
                    va="center", fontsize=NOTE, color=INK_2)
    ax.set_xticks([100, 200, 400, 600, 800, 1000])
    ax.set_xlim(60, 1110)
    ax.set_ylim(50, 92)
    ax.set_xlabel("RotNet pretraining epochs (batch 256)")
    ax.set_ylabel("Test top-1 (%)")
    ax.legend(frameon=False, loc="lower left", fontsize=NOTE + 1, handlelength=2.6)
    fig.subplots_adjust(left=0.1, right=0.93, top=0.97, bottom=0.17)
    save(fig, "poster_probe")


def batch_delta(ft):
    """10%-label fine-tune top-1 at batch 256 (open) and batch 1024 (filled), one row per method."""
    order = ["simclr", "simsiam", "rotnet", "supervised"]
    names = ["SimCLR", "SimSiam", "RotNet", "Supervised (scratch)"]
    fig, ax = plt.subplots(figsize=(13.4, 4.6))
    axes_style(ax)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=GRID, linewidth=1.2)
    ys = list(range(len(order)))[::-1]
    for y, m in zip(ys, order):
        a, b = ft[m, 256, 0.1], ft[m, 1024, 0.1]
        ax.plot([a, b], [y, y], color=C[m], linewidth=5, solid_capstyle="round", zorder=2)
        ax.plot(a, y, "o", markersize=17, markerfacecolor=WHITE, markeredgecolor=C[m], markeredgewidth=3.5, zorder=3)
        ax.plot(b, y, "o", markersize=17, color=C[m], markeredgecolor=WHITE, markeredgewidth=2, zorder=3)
        ax.text(96, y, f"{a:.1f} → {b:.1f}", va="center", fontsize=TICK, color=INK_2)
        ax.text(116, y, f"{b - a:+.1f}", va="center", ha="right", fontsize=TICK, color=INK, weight="bold")
    ax.set_yticks(ys, names)
    ax.set_xlim(58, 116)
    ax.spines["bottom"].set_bounds(58, 94)
    ax.set_xticks([60, 70, 80, 90])
    ax.set_ylim(-0.6, len(order) - 0.2)
    ax.set_xlabel("Fine-tune test top-1 at 10% labels (%)")
    ax.plot([], [], "o", markersize=15, markerfacecolor=WHITE, markeredgecolor=INK_2, markeredgewidth=3,
            label="batch 256")
    ax.plot([], [], "o", markersize=15, color=INK_2, label="batch 1024")
    ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(-0.02, 0.98), fontsize=LEG,
              handletextpad=0.3, columnspacing=1.2)
    fig.subplots_adjust(left=0.24, right=0.98, top=0.86, bottom=0.2)
    save(fig, "poster_batch_delta")


def _views(seed):
    """Two SimCLR-style views (resized crop, flip, color jitter) of the sample image."""
    import random
    from PIL import Image, ImageEnhance
    rng = random.Random(seed)
    base = Image.open(SAMPLE).convert("RGB")
    out = []
    for _ in range(2):
        s = rng.uniform(0.45, 0.75)
        w = int(32 * s ** 0.5 * 1.0)
        x0, y0 = rng.randint(0, 32 - w), rng.randint(0, 32 - w)
        im = base.crop((x0, y0, x0 + w, y0 + w)).resize((32, 32), Image.BICUBIC)
        if rng.random() < 0.5:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        for enh in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
            im = enh(im).enhance(rng.uniform(0.55, 1.45))
        out.append(im)
    return out


def method():
    """Paper-style schematic: real CIFAR-10 input, its views, the shared encoder f, heads, objective."""
    import numpy as np
    from PIL import Image
    from matplotlib.patches import Polygon, Rectangle, Circle
    W_, H_ = 11.2, 6.8                # logical units; drawn 13.4 in wide, so everything scales ~1.2x
    K = 13.4 / W_
    fig = plt.figure(figsize=(W_ * K, H_ * K))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W_)
    ax.set_ylim(0, H_)
    ax.axis("off")
    FS, SMALL, LW = 24 * K, 21 * K, 2.2 * K
    ENC = "#e4e7ec"

    def img(im, x, y, s):
        ax.imshow(np.asarray(im), extent=(x, x + s, y, y + s), interpolation="nearest", zorder=2)
        ax.add_patch(Rectangle((x, y), s, s, fill=False, ec=INK, lw=1.2, zorder=3))

    def arrow(x0, y0, x1, y1, style="-|>", ls="-"):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle=style, lw=LW, color=INK,
                                                            linestyle=ls, mutation_scale=20 * K, shrinkA=0, shrinkB=0))

    def trap(x, yc, w, h_in, h_out, label, fc=ENC):
        ax.add_patch(Polygon([(x, yc - h_in / 2), (x + w, yc - h_out / 2), (x + w, yc + h_out / 2),
                              (x, yc + h_in / 2)], closed=True, fc=fc, ec=INK, lw=LW, zorder=2))
        ax.text(x + w / 2, yc, label, ha="center", va="center", fontsize=FS, zorder=3)

    def title(y, m, text, loss):
        ax.add_patch(Rectangle((0.12, y - 0.13), 0.26, 0.26, color=C[m], lw=0))
        ax.text(0.5, y, text, ha="left", va="center", fontsize=FS, weight="bold", color=INK)
        ax.text(W_ - 0.1, y, loss, ha="right", va="center", fontsize=FS, color=INK)

    base = Image.open(SAMPLE).convert("RGB")
    X_IN, S_IN = 0.15, 0.95
    X_V = 1.55
    X_F, W_F = 3.0, 1.25
    X_G, W_G = 4.75, 0.7

    # ---- RotNet: one image, four rotations, one encoder pass each, 4-way classifier.
    yc = 5.5
    title(6.55, "rotnet", "RotNet: predict the rotation", r"$\mathcal{L}=-\log\,p_\theta(r \mid \mathrm{rot}_r(x))$")
    img(base, X_IN, yc - S_IN / 2, S_IN)
    s = 0.5
    for k, deg in enumerate([0, 90, 180, 270]):
        cx, cy = X_V + (k % 2) * (s + 0.08), yc + 0.04 - (k // 2) * (s + 0.08)
        img(base.rotate(deg), cx, cy, s)
    arrow(X_IN + S_IN + 0.08, yc, X_V - 0.08, yc)
    arrow(X_V + 2 * s + 0.16, yc, X_F - 0.08, yc)
    trap(X_F, yc, W_F, 1.25, 0.7, "$f$")
    arrow(X_F + W_F + 0.05, yc, X_G - 0.05, yc)
    trap(X_G, yc, W_G, 0.6, 0.45, "$g$", fc="#ffffff")
    arrow(X_G + W_G + 0.05, yc, 6.05, yc)
    probs = [0.06, 0.82, 0.07, 0.05]
    for k, p in enumerate(probs):
        ax.add_patch(Rectangle((6.05 + k * 0.6, yc - 0.42), 0.3, 0.85 * p / max(probs),
                               color=C["rotnet"] if k == 1 else "#c9ccd3", lw=0))
        ax.text(6.2 + k * 0.6, yc - 0.5, ["0°", "90°", "180°", "270°"][k], ha="center", va="top",
                fontsize=SMALL - 6 * K, color=INK_2)
    ax.text(8.55, yc, "cross-entropy over\n4 rotations;\none view per image", fontsize=SMALL, va="center",
            color=INK_2, linespacing=1.25)

    # ---- SimCLR and SimSiam: two augmented views through the same f.
    def two_branch(yc, m, ttl, loss):
        title(yc + 1.05, m, ttl, loss)
        img(base, X_IN, yc - S_IN / 2, S_IN)
        v1, v2 = _views(11 if m == "simclr" else 23)
        sv, dy = 0.64, 0.48
        for v, y in ((v1, yc + dy), (v2, yc - dy)):
            img(v, X_V + 0.25, y - sv / 2, sv)
            arrow(X_IN + S_IN + 0.08, yc, X_V + 0.17, y)
            arrow(X_V + 0.25 + sv + 0.08, y, X_F - 0.08, y)
            trap(X_F, y, W_F, 0.66, 0.4, "$f$")
            arrow(X_F + W_F + 0.05, y, X_G - 0.05, y)
            trap(X_G, y, W_G, 0.4, 0.3, "$g$", fc="#ffffff")
        ax.text(X_IN + S_IN + 0.2, yc + 0.47, "$t$", fontsize=FS, ha="center", va="center")
        ax.text(X_IN + S_IN + 0.2, yc - 0.47, "$t'$", fontsize=FS, ha="center", va="center")
        ax.text(X_F + W_F / 2, yc, "shared", ha="center", va="center", fontsize=SMALL - 3, color=INK_2)
        return v1, v2, dy

    yc = 3.2
    _, _, dy = two_branch(yc, "simclr", "SimCLR: contrast views", r"NT-Xent, $\tau = 0.5$")
    for y, lab in ((yc + dy, r"$z_i$"), (yc - dy, r"$z_j$")):
        arrow(X_G + W_G + 0.05, y, 5.95, y)
        ax.text(6.02, y, lab, fontsize=FS, va="center")
    # Embedding sketch: positives pulled together, other views pushed away.
    cx, cy, r = 7.05, yc, 0.66
    ax.add_patch(Circle((cx, cy), r, fill=False, ec="#9aa0aa", lw=1.4))
    on = lambda a, rr=r: (cx + rr * np.cos(a), cy + rr * np.sin(a))  # noqa: E731
    ai, aj = 1.3, -0.3
    mid = on((ai + aj) / 2, r * 0.97)
    for a in (ai, aj):
        ax.annotate("", mid, on(a), arrowprops=dict(arrowstyle="-|>", lw=2.0, color=C["simclr"],
                                                   mutation_scale=16, shrinkA=7, shrinkB=2))
        ax.add_patch(Circle(on(a), 0.075, color=C["simclr"], zorder=4))
    ax.text(*on(ai, r + 0.2), "$z_i$", fontsize=SMALL, ha="center", va="center")
    ax.text(*on(aj, r + 0.22), "$z_j$", fontsize=SMALL, ha="center", va="center")
    for a in (2.35, 3.25, 4.15):
        ax.annotate("", on(a + 0.35), on(a), arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#8b919c",
                                                             mutation_scale=13, shrinkA=6, shrinkB=0,
                                                             connectionstyle="arc3,rad=0.25"))
        ax.add_patch(Circle(on(a), 0.065, color="#8b919c", zorder=4))
    ax.text(8.55, yc, "attract the pair,\nrepel the other\n2N−2 views", fontsize=SMALL,
            va="center", color=INK_2, linespacing=1.25)

    yc = 0.95
    two_branch(yc, "simsiam", "SimSiam: predict the other view", r"$\mathcal{L}=-\cos(p_1,\ \mathrm{sg}(z_2))$")
    # Top branch: predictor h -> p1.  Bottom branch: stop-gradient on z2.
    y1, y2 = yc + dy, yc - dy
    arrow(X_G + W_G + 0.05, y1, 5.85, y1)
    trap(5.9, y1, 0.6, 0.36, 0.28, "$h$", fc="#ffffff")
    arrow(6.55, y1, 7.0, y1)
    ax.text(7.05, y1, r"$p_1$", fontsize=FS, va="center")
    ax.plot([X_G + W_G + 0.05, 6.95], [y2, y2], color=INK, lw=LW, ls=(0, (3, 2)))
    ax.text(6.0, y2 + 0.06, "stop-grad", fontsize=SMALL - 3, ha="center", va="bottom", color=INK_2)
    ax.text(7.05, y2, r"$z_2$", fontsize=FS, va="center")
    ax.text(8.55, yc, "no negatives;\nloss symmetrized\nover the two views", fontsize=SMALL, va="center",
            color=INK_2, linespacing=1.25)

    for y in (4.55, 2.27):
        ax.plot([0.12, W_ - 0.1], [y, y], color=GRID, lw=1.5)
    save(fig, "poster_method")


def main():
    team = os.path.join(RES, "pengyu")
    acc, random_init = r50.load_linear(os.path.join(RES, "linear.csv"), os.path.join(team, "linear.csv"))
    ft = r50.load_finetune(os.path.join(RES, "finetune.csv"), os.path.join(team, "finetune.csv"))
    label_fraction(ft)
    linear_epochs(acc, random_init)
    probe(acc)
    batch_delta(ft)
    method()


if __name__ == "__main__":
    main()
