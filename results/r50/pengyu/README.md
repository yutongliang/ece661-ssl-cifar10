# SimCLR, SimSiam and supervised results (Pengyu)

Transcribed by hand from two screenshots Pengyu shared on 2026-12-05: a fine-tune
table (1/3/5/10% labels, batch 256 and 1024) and a linear-evaluation bar chart
(epochs 100–1000). Linear-evaluation values come from the chart labels, so they
have one decimal place. Replace both files with his raw CSVs when he pushes them.

- `finetune.csv`: whole-network fine-tunes, plus the supervised baseline trained
  from scratch (`experiment = supervised`). Supervised batch 1024 at 1% is N/A
  in his table and is left out.
- `linear.csv`: frozen-encoder linear evaluation, 100% labels.
