"""Figure 1 of main-new.tex: the main result of each part, at full text width.

Left: fine-tuning accuracy of the three published methods at both pretraining batch sizes.
Right: accuracy of SimCLR and RotCLR on rotated images (converged probe, epoch 1,000), with the
batch-norm statistics from training and with statistics matched to the known angle.

    python docs/report/scripts/overview_figure.py
"""
import os

from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from figures import RES, r50, save
from rotation_bn_figure import matched
from rotclr_figure import LILAC, PURPLE, accuracy
from style import setup, panel, plt, TEXT_W, COLOR, LIGHT, MARKER, NAME

INK = "#3b3b3b"


def curves(ax):
    ft = r50.load_finetune(os.path.join(RES, "shared_protocol", "finetune.csv"),
                           os.path.join(RES, "pengyu", "finetune.csv"))
    xs = [100 * f for f in r50.FRACTIONS]
    for m in ("simclr", "simsiam", "rotnet", "supervised"):
        for b in (r50.BATCHES if m != "supervised" else (256,)):
            solid = b == 256
            ax.plot(xs, [ft[m, b, f] for f in r50.FRACTIONS], color=COLOR[m], lw=1.2,
                    ls="-" if solid else (0, (2, 1.5)), marker=MARKER[m], ms=3.8, mew=.5 if solid else .8,
                    mec="white" if solid else COLOR[m], mfc=COLOR[m] if solid else "white",
                    zorder=4 if solid else 3)
    first, last = ft["simclr", 256, r50.FRACTIONS[0]], ft["supervised", 256, r50.FRACTIONS[-1]]
    ax.text(.75, first + 4, f"{first:.1f}% with 500 labels", color="#a85600", fontsize=7.5, fontweight="bold", va="bottom")
    ax.text(10.5, last - 11.5, f"{last:.1f}% with\n5,000 labels", color=INK, fontsize=7.5, fontweight="bold", va="top", ha="right")
    ax.set_xticks(xs, [f"{x:g}%\n({500 * x:,.0f})" for x in xs])
    ax.set_xlim(0, 11)
    ax.set_ylim(20, 106)
    ax.set_xlabel("Labeled training images")
    ax.set_ylabel("Fine-tune top-1 (%)")
    handles = [Line2D([], [], color=COLOR[m], lw=1.2, marker=MARKER[m], ms=3.8, mec="white", mew=.5, label=label)
               for m, label in (("simclr", "SimCLR"), ("simsiam", "SimSiam"), ("rotnet", "RotNet"), ("supervised", "Scratch"))]
    handles += [Line2D([], [], color=INK, lw=1, label="batch 256"),
                Line2D([], [], color=INK, lw=1, ls=(0, (2, 1.5)), label="batch 1024")]
    return handles


def bars(ax):
    width = .36
    for x, (method, dark, light) in enumerate((("simclr", COLOR["simclr"], LIGHT["simclr"]), ("rotclr", PURPLE, LILAC))):
        upright, rotated = matched(method, 1000)
        for dx, value, color in ((-width / 2, accuracy(method, 1000)[1], light), (width / 2, rotated, dark)):
            ax.bar(x + dx, value, width * .94, color=color, zorder=3)
            ax.text(x + dx, value - 2.5, f"{value:.1f}", ha="center", va="top", fontsize=7.5, fontweight="bold",
                    color="white" if color == PURPLE else "black", zorder=5)
        ax.plot([x - width, x + width], [upright] * 2, color=INK, lw=1, ls=(0, (3, 1.5)), zorder=6)
    ax.set_xticks([0, 1], ["SimCLR", "RotCLR"], fontsize=7)
    ax.set_xlim(-.5, 1.5)
    ax.set_ylim(0, 106)
    ax.set_ylabel("Top-1 on rotated images (%)")
    return [Patch(color="#b9b9b9", label="BN from training"), Patch(color="#5f5f5f", label="BN matched to known angle"),
            Line2D([], [], color=INK, lw=1, ls=(0, (3, 1.5)), label="upright")]


def main():
    setup()
    fig = plt.figure(figsize=(TEXT_W, 1.8))
    axs = [fig.add_axes((x, .235, .42, .665)) for x in (.07, .575)]
    titles = ("Part 1: Fine-tuning accuracy with few labels",
              "Part 2: Accuracy on rotated images")
    for ax, draw, title, ncol in zip(axs, (curves, bars), titles, (3, 3)):
        panel(ax)
        handles = draw(ax)
        ax.set_yticks([20, 40, 60, 80, 100])
        ax.annotate(title, (0, 1), (-27, 4), xycoords="axes fraction", textcoords="offset points",
                    fontsize=7.5, fontweight="bold", va="bottom")
        if ax is axs[0]:
            ax.legend(handles=handles, loc="lower right", ncol=2, frameon=False, fontsize=6, handlelength=1.8,
                      columnspacing=.8, handletextpad=.4, borderaxespad=.1, labelspacing=.2)
        else:
            ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.44, -.14), ncol=3, frameon=False, fontsize=6,
                      handlelength=1.4, columnspacing=.8, handletextpad=.4, borderaxespad=.1)
    axs[1].grid(axis="x", visible=False)
    save(fig, "fig_overview")


if __name__ == "__main__":
    main()
