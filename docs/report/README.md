# Final report

NeurIPS 2026 style (the course's "Paper template"), at most 6 pages before the
references. The team contributions and AI disclosure come after the references and
do not count toward the limit.

| File | Contents |
|---|---|
| `main.tex`, `sections/` | Report source, one file per section |
| `sections/rotclr.tex` | RotCLR, added after the poster session (Figure 4 is drawn by `scripts/rotclr_figure.py`) |
| `sections/rotclr_numbers.tex` | Every RotCLR number; unfilled ones print a red "??" |
| `sections/new_since_poster.tex` | The box on page 1 that points to RotCLR |
| `supplement.tex` | Separate supplementary material (per-checkpoint table, gain, protocol and batch tables, ResNet-20 study) |
| `refs.bib` | References |
| `neurips_2026.sty` | Style from the NeurIPS 2026 formatting instructions |

The figures in the main report are in `figures/` and come from `scripts/figures.py`; the gain and
batch tables in the supplement come from `scripts/tables.py`. The supplement reads its figures from
`results/r50/figures/` (`scripts/plot_r50.py` at the repository root) and `results/rotnet/`.
Build from this folder with [Tectonic](https://tectonic-typesetting.github.io):

```bash
tectonic main.tex
tectonic supplement.tex
```
