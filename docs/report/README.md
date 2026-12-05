# Final report

NeurIPS 2026 style (the course's "Paper template"), at most 6 pages before the
references. The team contributions and AI disclosure come after the references and
do not count toward the limit.

| File | Contents |
|---|---|
| `main.tex`, `sections/` | Report source, one file per section |
| `supplement.tex` | Separate supplementary material (per-checkpoint table, ResNet-20 study) |
| `refs.bib` | References |
| `neurips_2026.sty` | Style from the NeurIPS 2026 formatting instructions |

Figures are read from `results/r50/figures/` and `results/rotnet/`; regenerate them with
`scripts/plot_r50.py`. Build from this folder with [Tectonic](https://tectonic-typesetting.github.io):

```bash
tectonic main.tex
tectonic supplement.tex
```

Open items are marked `\todo{...}` and print in red. Search for `TODO` before submitting.
