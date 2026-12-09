"""Tables 4 and 5 of the report, computed from the result CSVs so the numbers cannot drift.

    tables/gain.tex   fine-tune gain over training from scratch per label fraction (batch 256)
    tables/batch.tex  change from batch 256 to 1024 per label fraction, with fine-tune batch and updates

    python docs/report/scripts/tables.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(REPORT))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import plot_r50 as r50  # noqa: E402

RES = os.path.join(ROOT, "results", "r50")
OUT = os.path.join(REPORT, "tables")
F = r50.FRACTIONS


def fmt(v, sign=False):
    if v is None:
        return "--"
    v = round(v, 1) + 0.0  # avoid -0.0
    return (f"${v:+.1f}$" if v else "$0.0$") if sign else f"{v:.1f}"


def gain(ft):
    rows = []
    for m in ("simclr", "simsiam", "rotnet"):
        g = [ft[m, 256, f] - ft["supervised", 256, f] for f in F]
        own = ft[m, 256, 0.1] - ft[m, 256, 0.01]
        rows.append(f"    {r50.NAMES[m]} & " + " & ".join(fmt(v) for v in g) + f" & {fmt(own, True)} \\\\")
    return "\n".join([
        r"\begin{tabular}{@{}lrrrrr@{}}", r"  \toprule",
        r"  & \multicolumn{4}{c}{Gain over scratch, by labels} & Own gain \\",
        r"  \cmidrule(lr){2-5}\cmidrule(l){6-6}",
        r"  Method & 1\% & 3\% & 5\% & 10\% & 1\%$\to$10\% \\", r"  \midrule", *rows,
        r"  \bottomrule", r"\end{tabular}"])


def batch(ft, ft_old):
    def delta(src, m, f):
        a, b = src.get((m, 256, f)), src.get((m, 1024, f))
        return None if a is None or b is None else b - a
    spec = [  # label, source, method, fine-tune batch (256 run / 1024 run), updates at 10%
        ("SimCLR", ft, "simclr", "256 / 256", "20k / 20k"),
        ("SimSiam", ft, "simsiam", "256 / 256", "20k / 20k"),
        ("RotNet", ft, "rotnet", "256 / 256", "20k / 20k"),
        ("Supervised", ft, "supervised", "256 / 1024", "20k / 5k"),
        ("RotNet, earlier pipeline", ft_old, "rotnet", "256 / 1024", "1.9k / 0.4k"),
    ]
    rows = []
    for i, (name, src, m, fb, up) in enumerate(spec):
        if i == len(spec) - 1:
            rows.append(r"  \midrule")
        rows.append(f"  {name} & {fb} & {up} & " + " & ".join(fmt(delta(src, m, f), True) for f in F) + r" \\")
    return "\n".join([
        r"\begin{tabular}{@{}lllrrrr@{}}", r"  \toprule",
        r"  & Fine-tune & Updates & \multicolumn{4}{c}{Change, batch 256 $\to$ 1024} \\",
        r"  \cmidrule(l){4-7}",
        r"  Method & batch & at 10\% & 1\% & 3\% & 5\% & 10\% \\", r"  \midrule", *rows,
        r"  \bottomrule", r"\end{tabular}"])


def main():
    team = os.path.join(RES, "pengyu")
    ft = r50.load_finetune(os.path.join(RES, "shared_protocol", "finetune.csv"), os.path.join(team, "finetune.csv"))
    ft_old = r50.load_finetune(os.path.join(RES, "finetune.csv"))
    os.makedirs(OUT, exist_ok=True)
    for name, body in (("gain", gain(ft)), ("batch", batch(ft, ft_old))):
        with open(os.path.join(OUT, f"{name}.tex"), "w") as f:
            f.write(body + "\n")
        print(body)


if __name__ == "__main__":
    main()
