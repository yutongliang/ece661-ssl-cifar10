"""Figure 4 of main-new.tex: upright and rotated accuracy over pretraining, with the batch-norm
statistics kept from training or matched to the angle of the test images.

    python docs/report/scripts/rotation_bn_figure.py
"""
import json
import os

from figures import RES, save
from rotclr_figure import EPOCHS, LILAC, PURPLE, accuracy
from style import setup, panel, tag, plt, SIDE_W, COLOR, LIGHT


def matched(method, epoch):
    with open(os.path.join(RES, "angle_bn", f"{method}_e{epoch:04d}.json")) as stream:
        d = json.load(stream)
    return 100 * d["matched"]["0"], 100 * d["matched_rotated_mean"]


def main():
    setup()
    series = [("SimCLR", "simclr", accuracy, COLOR["simclr"], "-", "s"),
              ("SimCLR, matched", "simclr", matched, "#c46a10", (0, (2, 1.5)), "D"),
              ("RotCLR", "rotclr", accuracy, PURPLE, "-", "o"),
              ("RotCLR, matched", "rotclr", matched, LILAC, (0, (4, 1.5)), "^")]
    fig, axs = plt.subplots(1, 2, figsize=(SIDE_W, 1.95), layout="constrained")
    for side, (ax, title) in enumerate(zip(axs, ("Upright images", "Rotated images"))):
        panel(ax)
        for label, method, source, color, ls, marker in series:
            ax.plot(EPOCHS, [source(method, e)[side] for e in EPOCHS], color=color, lw=1.1, ls=ls,
                    marker=marker, ms=3.2, mec="white", mew=.5, label=label, zorder=3)
        ax.set_xticks([200, 400, 600, 800, 1000], ["200", "400", "600", "800", "1k"])
        ax.set_xlabel("Pretraining epochs")
        tag(ax, title)
    axs[0].set_ylim(82, 95.5)
    axs[0].set_yticks([82, 85, 88, 91, 94])
    axs[1].set_ylim(20, 106)
    axs[1].set_yticks([20, 40, 60, 80, 100])
    axs[0].set_ylabel("Test top-1 (%)")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside upper center", ncol=4, frameon=False,
               fontsize=6, handlelength=1.8, columnspacing=.8, handletextpad=.4)
    save(fig, "fig_rotation_bn")


if __name__ == "__main__":
    main()
