# Paper

LaTeX source of "Typing Time Speculation: Why Wait for Enter on a Local Inference
Box?".

## Build

There is no Makefile. From the repository root:

```
tectonic paper/main.tex
```

Tectonic 0.15.0 runs BibTeX and as many passes as needed, and writes
`paper/main.pdf`. It fetches TeX packages on first use, so the first build needs
network access.

## Generated inputs

`paper/tables/*.tex` and `paper/figures/*.pdf` (and `.png`) are written by the
report generator, never by hand. From `harness/`:

```
python -m specbench.report ../results/<run_id> [more run folders] --paper ../paper
```

With no run folders it writes the same files with every cell reading "not
measured", so the paper compiles before any result exists. Each table caption and
figure footer names the run ids, engine commit and GPU power limit it came from.
Run the report again after every new run, then rebuild.

The report also reads `microbench*.jsonl` files from each run folder (prefill
curve and TTFT-by-case lines); the line formats are documented at the top of
`harness/specbench/report.py`.

The sections after Results have their own generators, one `textables.py` beside
the run it reads; each is run with the paper folder (or its `tables/`) as its
argument and says so in its first lines. The one that writes the charts and the
tables of the last section is
`results/20261203T142541Z-predictpp-array-h1/textables.py ../../paper`. The
charts are pgfplots source (`figures/fig_*.tex`) in the style `main.tex`
defines as `ttsbar`.

## Layout

| Path | What |
|---|---|
| `main.tex` | preamble, title, section list, bibliography |
| `sections/*.tex` | one file per section |
| `references.bib` | arXiv papers and web sources (marked "Web source") |
| `tables/`, `figures/` | generated; do not edit |

The prose carries no measured numbers; only definitions and settings (kill-criteria
thresholds, window sizes). Every measured number comes from a generated table.
