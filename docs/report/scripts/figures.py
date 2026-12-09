"""Figures 1-3 of the report, drawn at their printed sizes in the ECE 662 report style.

    fig_label_fraction  fine-tune top-1 vs label fraction, one panel per batch (shared protocol)
    fig_linear_bars     linear-eval top-1 per saved epoch, six bars per epoch (as on the poster)
    fig_probe           four probes on the same frozen RotNet encoders, one panel per batch

Data come from results/r50 through the loaders in scripts/plot_r50.py. Run from anywhere:

    python docs/report/scripts/figures.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(REPORT))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, HERE)
import plot_r50 as r50  # noqa: E402
from style import setup, panel, tag, plt, TEXT_W, SIDE_W, COLOR, LIGHT, MARKER, NAME  # noqa: E402

RES = os.path.join(ROOT, "results", "r50")
OUT = os.path.join(REPORT, "figures")
setup()


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, f"{name}.pdf"))
    fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=300)
    plt.close(fig)
    print("Wrote", name)


def line(ax, xs, ys, m, label):
    ax.plot(xs, ys, color=COLOR[m], lw=1.1, ls=(0, (4, 2)) if m == "supervised" else "-",
            marker=MARKER[m], ms=3.2, mec="white", mew=.5, label=label, zorder=3)


def label_fraction(ft):
    fig, axs = plt.subplots(1, 2, figsize=(SIDE_W, 1.95), sharey=True, layout="constrained")
    xs = [f * 100 for f in r50.FRACTIONS]
    for ax, b in zip(axs, r50.BATCHES):
        panel(ax)
        for m in ("simclr", "simsiam", "rotnet", "supervised"):
            pts = [(x, ft[m, b, f]) for x, f in zip(xs, r50.FRACTIONS) if (m, b, f) in ft]
            line(ax, [x for x, _ in pts], [y for _, y in pts], m, NAME[m])
        ax.set_xticks(xs, [f"{x:g}%" for x in xs])
        ax.set_xlim(0, 11)
        ax.set_ylim(20, 106)
        ax.set_yticks([20, 40, 60, 80, 100])
        ax.set_xlabel("Labeled images")
        tag(ax, f"Batch {b}")
    axs[0].set_ylabel("Fine-tune top-1 (%)")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="outside upper center", ncol=4, frameon=False,
               fontsize=6, handlelength=1.6, columnspacing=.9, handletextpad=.4)
    save(fig, "fig_label_fraction")


def linear_bars(acc):
    fig, ax = plt.subplots(figsize=(TEXT_W, 1.75), layout="constrained")
    panel(ax)
    ax.grid(axis="x", visible=False)
    series = [(m, b) for m in ("simclr", "simsiam", "rotnet") for b in r50.BATCHES]
    width = .84 / len(series)
    for i, (m, b) in enumerate(series):
        xs = [k + (i - (len(series) - 1) / 2) * width for k in range(len(r50.EPOCHS))]
        ys = [acc[m, b, e] for e in r50.EPOCHS]
        ax.bar(xs, [y - 50 for y in ys], width * .88, bottom=50, color=COLOR[m] if b == 1024 else LIGHT[m],
               label=f"{NAME[m]}, B={b}", zorder=3)
    ax.set_xticks(range(len(r50.EPOCHS)), [str(e) for e in r50.EPOCHS])
    ax.set_xlim(-.55, len(r50.EPOCHS) - .45)
    ax.set_ylim(50, 95)
    ax.set_yticks(range(50, 96, 5))
    ax.set_xlabel("Pretraining epochs")
    ax.set_ylabel("Linear eval top-1 (%)")
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncol=6, frameon=False,
               fontsize=6, handlelength=1.2, columnspacing=1, handletextpad=.4)
    save(fig, "fig_linear_bars")


PROBES = [  # key, label, color, linestyle, marker
    ("layer3", "L-BFGS, layer3", "#59a14f", (0, (4, 2)), "^"),
    ("layer4", "L-BFGS, layer4", "#b07aa1", "-", "s"),
    ("sgd", "SGD, RotNet probe", "#4e79a7", "-", "o"),
    ("shared", "SGD, shared probe", "#e15759", "-", "D"),
]


def probe(acc, shared, lbfgs, long_sgd):
    fig, axs = plt.subplots(1, 2, figsize=(SIDE_W, 1.95), sharey=True, layout="constrained")
    for ax, b in zip(axs, r50.BATCHES):
        panel(ax)
        series = {"shared": {e: shared.get(("rotnet", b, e)) for e in r50.EPOCHS},
                  "sgd": {e: acc.get(("rotnet", b, e)) for e in r50.EPOCHS},
                  "layer4": {e: lbfgs.get((b, "layer4", e)) for e in r50.EPOCHS},
                  "layer3": {e: lbfgs.get((b, "layer3", e)) for e in r50.EPOCHS}}
        for key, label, color, ls, mk in PROBES:
            pts = [(e, y) for e, y in series[key].items() if y is not None]
            ax.plot([e for e, _ in pts], [y for _, y in pts], color=color, lw=1.1, ls=ls, marker=mk, ms=3,
                    mec="white", mew=.5, label=label, zorder=3)
        ext = sorted((e, y) for (bb, e), y in long_sgd.items() if bb == b)
        if ext:
            ax.plot([e for e, _ in ext], [y for _, y in ext], ls="", marker="D", ms=3.6, mfc="white",
                    mec="#4e79a7", mew=.9, label="SGD, RotNet probe, 300 ep.", zorder=4)
        ax.set_xticks([200, 400, 600, 800, 1000], ["200", "400", "600", "800", "1k"])
        ax.set_xlim(50, 1050)
        ax.set_ylim(10, 103)
        ax.set_yticks([20, 40, 60, 80, 100])
        ax.set_xlabel("Pretraining epochs")
        tag(ax, f"Batch {b}")
    axs[0].set_ylabel("Test top-1 (%)")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside upper center", ncol=3, frameon=False, fontsize=6,
               handlelength=1.6, columnspacing=.9, handletextpad=.4)
    save(fig, "fig_probe")


def main():
    team = os.path.join(RES, "pengyu")
    shared_dir = os.path.join(RES, "shared_protocol")
    acc, _ = r50.load_linear(os.path.join(RES, "linear.csv"), os.path.join(team, "linear.csv"))
    acc_shared, _ = r50.load_linear(os.path.join(shared_dir, "linear.csv"), os.path.join(team, "linear.csv"))
    ft_shared = r50.load_finetune(os.path.join(shared_dir, "finetune.csv"), os.path.join(team, "finetune.csv"))
    label_fraction(ft_shared)
    linear_bars(acc)
    probe(acc, acc_shared, *r50.load_diagnostic(os.path.join(RES, "diagnostics")))


if __name__ == "__main__":
    main()
