# Resistance-based graph clustering: a small empirical study

TAGT Project 2. Rushikesh Vishwasrao and Arjun Maneesh Agarwal.

**Read `Report.pdf`** (built from the LaTeX source in `report/`). Everything else here produces it.

## Question

On what kinds of graphs does spectral clustering with the resistance Laplacian (Deshpande and Lather, arXiv:2609.04768) give useful two-way partitions, and how does it compare with ordinary Laplacian clustering?

## Files

| File | What it is |
|---|---|
| `Report.pdf` | The report, compiled from `report/main.tex` |
| `report/` | LaTeX source: `main.tex` (text), `make_tables.py` (writes `tables/*.tex` from the CSVs), `build.py` (tables + pdflatex + copy to `Report.pdf`) |
| `Report.ipynb` / `Report.html` | Companion notebook with the same analysis as runnable code (generated; do not edit by hand) |
| `reslap.py` | The four methods (L, Lsym, R, Rsym), rounding rules, scores and diagnostics |
| `graphs.py` | Graph generators and the real data sets |
| `test_reslap.py` | 24 checks: hand examples and the paper's identities |
| `run_experiments.py` | Focused experiments E1 to E5, written to `results/*.csv` |
| `stress_test/` | Stage 1 screening: 36 families, 1,756 graphs, in `stress_test/results/stress_clustering_all.csv`. `STRESS_TEST_REPORT.md` there is working notes only |
| `plots.py` | All figures, written to `figures/` |
| `report_text.py` | Prose of the companion notebook |
| `build_report.py` | Draws the figures and builds `Report.ipynb` |
| `make_html.py` | Notebook to `Report.html` |
| `2609.04768v1.pdf` | The paper |
| `PLAN.md`, `HANDOFF.md` | Old planning notes, superseded |

## How the study is organised

1. **Checks** (`test_reslap.py`).
2. **Screening** (`stress_test/`): many graph families, to find where the methods disagree.
3. **Focused experiments** (`run_experiments.py`): E1 separation and regularity, E2 density, E3 tails and extra edges, E4 scale-free communities, E5 unequal size and density. Plus real data inside the report.
4. **Explanation**: two ratios. The cap ratio ρ from the paper's Theorem 2.16 for R, and a ratio ν for Rsym from a short proposition proved in Section 3.2 of the report.

## Reproduce

```
python test_reslap.py
python stress_test/stress_clustering.py
python stress_test/test_invariants.py
python stress_test/analyze_stress.py
python run_experiments.py
python build_report.py
python report/build.py
python make_html.py      # optional: the companion notebook as HTML
```

Python 3.12 with numpy, scipy, pandas, networkx, scikit-learn, matplotlib, nbformat, nbclient, nbconvert, and a LaTeX installation with `pdflatex` (TinyTeX works). Every random graph is drawn from a fixed seed, so the numbers come out the same on every run.
