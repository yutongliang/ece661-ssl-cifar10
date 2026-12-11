"""Tables of the supplement on angle-matched batch-norm statistics, from results/r50/angle_bn.

    tables/angle_grid.tex   accuracy for every pair of statistics angle and test angle, epoch 1,000
    tables/angle_epoch.tex  matched accuracy by pretraining epoch

    python docs/report/scripts/angle_bn_tables.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.dirname(HERE)
RES = os.path.join(os.path.dirname(os.path.dirname(REPORT)), "results", "r50", "angle_bn")
ANGLES = ("0", "90", "180", "270")
EPOCHS = (100, 200, 300, 500, 700, 1000)


def load(method, epoch):
    with open(os.path.join(RES, f"{method}_e{epoch:04d}.json")) as stream:
        return json.load(stream)


def write(name, lines):
    with open(os.path.join(REPORT, "tables", f"{name}.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    sim, rot = load("simclr", 1000)["grid"], load("rotclr", 1000)["grid"]
    head = " & ".join(rf"${a}^\circ$" for a in ANGLES)
    cell = lambda g, s, k: (rf"\textbf{{{100 * g[s][k]:.1f}}}" if s == k else f"{100 * g[s][k]:.1f}")  # noqa: E731
    write("angle_grid", [
        r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"  \toprule",
        r"  Statistics & \multicolumn{4}{c}{SimCLR, test images at} & \multicolumn{4}{c}{RotCLR, test images at} \\",
        r"  \cmidrule(lr){2-5}\cmidrule(l){6-9}", rf"  from & {head} & {head} \\", r"  \midrule",
        *[rf"  ${s}^\circ$ & " + " & ".join(cell(g, s, k) for g in (sim, rot) for k in ANGLES) + r" \\" for s in ANGLES],
        r"  \bottomrule", r"\end{tabular}"])
    rows = []
    for name, method in (("SimCLR", "simclr"), ("RotCLR", "rotclr")):
        runs = [load(method, e) for e in EPOCHS]
        rows.append(f"  {name} & upright & " + " & ".join(f"{100 * d['matched']['0']:.1f}" for d in runs) + r" \\")
        rows.append("   & rotated & " + " & ".join(f"{100 * d['matched_rotated_mean']:.1f}" for d in runs) + r" \\")
    write("angle_epoch", [
        r"\begin{tabular}{@{}llrrrrrr@{}}", r"  \toprule",
        "  Method & Test images & " + " & ".join(str(e) for e in EPOCHS) + r" \\", r"  \midrule", *rows,
        r"  \bottomrule", r"\end{tabular}"])


if __name__ == "__main__":
    main()
