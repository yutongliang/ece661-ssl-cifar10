# Final report

NeurIPS 2026 style (the course's "Paper template"), at most 6 pages before the
references. The team contributions are inside the 6 pages and only the AI disclosure,
which does not count toward the limit, comes after the references.

| File | Contents |
|---|---|
| `main-new.tex`, `sections-new/` | Submitted report (batch size vs. method, then RotCLR), one file per section |
| `sections-new/rotclr_numbers.tex` | Every RotCLR number; unfilled ones print a red "??" |
| `supplement-new.tex` | Supplement that goes with `main-new.tex` |
| `archive/` | Earlier version that followed the poster (`main.tex`, `supplement.tex`, `sections/`); kept for reference and no longer builds in place |
| `refs.bib` | References |
| `neurips_2026.sty` | Style from the NeurIPS 2026 formatting instructions |

The figures in the main report are in `figures/` and come from `scripts/figures.py`; the gain and
batch tables in the supplement come from `scripts/tables.py`. The supplement reads its figures from
`results/r50/figures/` (`scripts/plot_r50.py` at the repository root).
Build from this folder with [Tectonic](https://tectonic-typesetting.github.io):

```bash
tectonic main-new.tex
tectonic supplement-new.tex
```
