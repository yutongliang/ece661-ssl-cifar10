"""Figure 4 of the report: what RotCLR gains and loses, from results/r50/rotation.

    python docs/report/scripts/rotclr_figure.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from style import setup, panel, tag, plt, SIDE_W, COLOR  # noqa: E402

REPORT = os.path.dirname(HERE)
RES = os.path.join(os.path.dirname(os.path.dirname(REPORT)), "results", "r50", "rotation")
EPOCHS = (100, 200, 300, 500, 700, 1000)
PURPLE, LILAC = "#7b3fa0", "#b795cf"


def accuracy(method, epoch, suffix=""):
    with open(os.path.join(RES, f"{method}_e{epoch:04d}{suffix}.json")) as stream:
        by_angle = json.load(stream)["class_top1_by_angle"]
    return 100 * by_angle["0"], 100 * sum(by_angle[a] for a in ("90", "180", "270")) / 3


def main():
    setup()
    series = [("SimCLR", "simclr", "", COLOR["simclr"], "-", "s"),
              ("RotCLR", "rotclr", "", PURPLE, "-", "o"),
              ("RotCLR, batch norm recomputed", "rotclr", "_bnrecal", LILAC, (0, (4, 1.5)), "^")]
    fig, (left, right) = plt.subplots(1, 2, figsize=(SIDE_W, 1.72), layout="constrained")
    for i, (label, method, suffix, color, ls, marker) in enumerate(series):
        left.plot(EPOCHS, [accuracy(method, e, suffix)[0] for e in EPOCHS], color=color, lw=1.2, ls=ls,
                  marker=marker, ms=3.4, mec="white", mew=.5, label=label, zorder=3)
        rotated = accuracy(method, 1000, suffix)[1]
        right.bar(i, rotated, .62, color=color, zorder=3)
        right.text(i, rotated + 1.5, f"{rotated:.1f}", ha="center", va="bottom", fontsize=7, fontweight="bold")
    for ax, title in ((left, "Upright images"), (right, "Rotated images")):
        panel(ax)
        tag(ax, title)
    left.set_ylim(82, 95.5)
    left.set_yticks([82, 85, 88, 91, 94])
    left.set_xticks([200, 400, 600, 800, 1000], ["200", "400", "600", "800", "1k"])
    left.set_xlabel("Pretraining epochs")
    left.set_ylabel("Test top-1 (%)")
    right.grid(axis="x", visible=False)
    right.set_ylim(0, 100)
    right.set_xlim(-.6, 2.6)
    right.set_xticks([0, 1, 2], ["SimCLR", "RotCLR", "RotCLR,\nrecomputed"])
    fig.legend(*left.get_legend_handles_labels(), loc="outside upper center", ncol=3, frameon=False,
               fontsize=6, handlelength=1.8, columnspacing=.9, handletextpad=.4)
    for ext, dpi in (("pdf", None), ("png", 300)):
        fig.savefig(os.path.join(REPORT, "figures", f"fig_rotclr.{ext}"), dpi=dpi)


if __name__ == "__main__":
    main()
