"""Figure 2 of main-new.tex: fig_linear_bars with the values of SimCLR Figure B.7 marked on our bars.

The paper prints no numbers for that figure. results/r50/references/simclr_figure_b7.csv holds the bar
heights measured from the vector graphics of the PDF (arXiv 2002.05709v3, page 18), each the mean of
3 runs with learning rates 0.5, 1.0 and 1.5 at temperature 0.5.

    python docs/report/scripts/figure_b7.py
"""
import csv
import os

from figures import RES, r50, save
from style import panel, plt, TEXT_W, COLOR, LIGHT, NAME


def paper():
    with open(os.path.join(RES, "references", "simclr_figure_b7.csv")) as f:
        return {(int(r["batch_size"]), int(r["epoch"])): float(r["linear_top1_mean_of_3_lrs"]) for r in csv.DictReader(f)}


def main():
    acc, _ = r50.load_linear(os.path.join(RES, "linear.csv"), os.path.join(RES, "pengyu", "linear.csv"))
    ref = paper()
    fig, ax = plt.subplots(figsize=(TEXT_W, 1.75), layout="constrained")
    panel(ax)
    ax.grid(axis="x", visible=False)
    series = [(m, b) for m in ("simclr", "simsiam", "rotnet") for b in r50.BATCHES]
    width = .84 / len(series)
    for i, (m, b) in enumerate(series):
        xs = [k + (i - (len(series) - 1) / 2) * width for k in range(len(r50.EPOCHS))]
        ax.bar(xs, [acc[m, b, e] - 50 for e in r50.EPOCHS], width * .88, bottom=50,
               color=COLOR[m] if b == 1024 else LIGHT[m], label=f"{NAME[m]}, B={b}", zorder=3)
        if m == "simclr":
            ax.plot(xs, [ref[b, e] for e in r50.EPOCHS], ls="", marker="_", ms=5.5, mew=1.3, color="black",
                    label="Paper (SimCLR)" if b == 1024 else None, zorder=5)
    ax.set_xticks(range(len(r50.EPOCHS)), [str(e) for e in r50.EPOCHS])
    ax.set_xlim(-.55, len(r50.EPOCHS) - .45)
    ax.set_ylim(50, 96)
    ax.set_yticks(range(50, 96, 5))
    ax.set_xlabel("Pretraining epochs")
    ax.set_ylabel("Linear eval top-1 (%)")
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(x) for x in labels if not x.startswith("Paper")] + [labels.index("Paper (SimCLR)")]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="outside upper center", ncol=7,
               frameon=False, fontsize=6, handlelength=1.1, columnspacing=.7, handletextpad=.3)
    save(fig, "fig_linear_bars_b7")


if __name__ == "__main__":
    main()
