# Reproducibility package

This package accompanies the manuscript *Budgeted Keypoint Selection for Image Registration: A Controlled Benchmark and Practical Guidelines* (Zeyu Zhang, Shihezi University, 2026).

## Contents

- `code/` — table and figure generators (`build_q4_tables.py`, `make_q4_figs.py`, `make_q4_figs_ci.py`, `make_ci_table.py`), the joint-budget runner (`run_joint_budget.py`), the budget-curve runner (`run_budget_curve.py`), and the early-exit validation scripts (`delta_budget.py`, `delta_ci.py`, `validate_early_exit_192.py`).
- `data/pairs/` — per-pair component results (five RANSAC seeds per pair) for the five detectors and four budgets, including the adaptive ablations.
- `data/pairs_anms/` — the same component pipeline with ANMS and quadtree added, for all five detectors and all four budgets; source of the ANMS/quadtree columns and the full CI table.
- `data/joint/` — per-pair joint keypoint/matcher budget results for SuperPoint and ALIKED.
- `tables/` — every CSV used in the manuscript tables, including the full 20-cell confidence-interval table and the four-budget failure table.
- `figures/` — the four PDF/PNG figures; Figures 1, 2, and 4 include cluster-bootstrap error bars.
- `manuscript/` — `main_jei.tex`/`main_jei.pdf` (JEI review, double-spaced, 12 pt), `main_jei_inline.tex`/`.pdf` (inline-float variant), `main_spie.tex`/`main_spie.pdf` (SPIE v3.4 formatted reference), `spie.cls`, and the earlier generic `main.tex`/`main.pdf`.
- `requirements.txt`, `LICENSE.md`, `CITATION.cff`, `.zenodo.json` — environment, license, and deposit metadata.

## Quick start

```
python -m pip install -r requirements.txt
python code/make_q4_figs_ci.py     # Figures 1, 2, 4 with 95% cluster-bootstrap CIs
python code/make_ci_table.py       # full 20-cell CI table + Supplementary Table S1 source
python code/build_q4_tables.py     # main, joint, and metric tables
python code/make_q4_figs.py        # generic figures
```

`make_q4_figs_ci.py` reads `data/pairs/` and `data/joint/` by default; set `Q4_PAIRS` and `Q4_JOINT` to override. It computes AA@5 as the median corner error over the five seeds followed by the mean over thresholds 1..5, and bootstraps over HPatches sequences (5,000 resamples).

## Data

HPatches and the Oxford affine set are public and are not redistributed here. The full detector/matcher pipeline expects the HPatches directory at `HPATCHES_ROOT` (default `data/hpatches-sequences-release`); see `code/run_budget_curve.py` and `code/run_joint_budget.py`. The result CSVs needed for the tables and figures are included under `data/`.

## Notes

- No model weights are included; SuperPoint, ALIKED, and LightGlue weights are public and must be downloaded separately.
- The latency numbers are system-level (CPU brute force, GPU LightGlue) and should be re-measured on the target platform.
- All six rules (top-k, ANMS, quadtree, fixed 8x8, uniformG, AG) are run at all four budgets; `data/pairs_anms/` contains the same-pipeline ANMS/quadtree re-run.
- `build_q4_tables.py` writes the main, joint, and metric tables; `make_ci_table.py` writes the full 20-cell CI table and the Supplementary Table S1 source.
