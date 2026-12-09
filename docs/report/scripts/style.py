"""Shared figure style for the report, following the ECE 662 final report: grey panels with a
white grid, Arial at 7 pt, and every figure drawn at its printed size so nothing is rescaled."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BG = "#d4d4d4"
TEXT_W = 5.5          # NeurIPS \linewidth in inches
SIDE_W = 3.55         # figure width when the caption sits beside it
# Methods use Tableau 10 slots; batch 256 is the light partner of the batch-1024 color.
COLOR = {"simclr": "#f28e2b", "simsiam": "#59a14f", "rotnet": "#4e79a7", "supervised": "#3b3b3b"}
LIGHT = {"simclr": "#ffbe7d", "simsiam": "#8cd17d", "rotnet": "#a0cbe8"}
MARKER = {"simclr": "s", "simsiam": "^", "rotnet": "o", "supervised": "D"}
NAME = {"simclr": "SimCLR", "simsiam": "SimSiam", "rotnet": "RotNet", "supervised": "Supervised"}


def setup():
    plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.titlesize": 7,
                         "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
                         "legend.fontsize": 6.5, "mathtext.default": "regular", "pdf.fonttype": 42})


def panel(ax):
    ax.set_facecolor(BG)
    ax.set_axisbelow(True)
    ax.grid(color="white", lw=.6, alpha=.5)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(length=2, pad=1.5)


def tag(ax, text):
    """Bold panel label inside the top-left corner, as in the ECE 662 figures."""
    ax.text(.03, .96, text, transform=ax.transAxes, va="top", ha="left", fontweight="bold", zorder=6)
