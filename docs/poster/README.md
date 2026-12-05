# Poster

First version of the Team 38 poster on the ECE 661 poster template, scaled to a
48 × 27 in print. Sections follow the course guidelines: introduction and
contributions, methodology, results, ablations, conclusion, references.

| File | Contents |
|---|---|
| `ECE661_Poster_Team38.pptx` | Editable poster (open in PowerPoint or upload to Google Slides) |
| `preview.png` | Preview rendered from the same layout, for checking fit |
| `make_figures.py` | Poster figures at print size, in `figures/` |
| `build_poster.py` | Builds the PPTX and the preview from the layout in `layout()` |

```bash
python docs/poster/make_figures.py
python docs/poster/build_poster.py docs/poster/ECE661_Poster_Template.pptx
```

The template (`ECE661_Poster_Template.pptx`, exported from the course Google Slides
link) stays local, like the other course documents. Export the final PDF from
PowerPoint or Google Slides. SimCLR, SimSiam and supervised numbers come from
`results/r50/pengyu/`, transcribed from Pengyu's tables.
