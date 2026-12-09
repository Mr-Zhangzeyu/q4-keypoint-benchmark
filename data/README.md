# Data

- `pairs/` — per-pair component results (`comp_<detector>_640_n<budget>_pairs.csv`), five RANSAC seeds per pair, including the adaptive ablations. These are the raw inputs of the AA@5 and confidence-interval computations.
- `pairs_anms/` — the same component pipeline with ANMS and quadtree added, for all five detectors and all four budgets. These supply the ANMS/quadtree columns of the main table and the full CI table.
- `pairs_main/` — the earlier main-run results (`bag_<detector>_640_n<budget>_pairs.csv`) retained as an archive; the re-run in `pairs_anms/` reproduces its ANMS/quadtree values exactly.
- `joint/` — per-pair joint keypoint/matcher budget results for SuperPoint and ALIKED (`joint_<detector>.csv`), produced by `code/run_joint_budget.py`.
- `archive/` — the archived component table and Oxford table used by `code/build_q4_tables.py`.

HPatches and the Oxford affine set are public and are not redistributed. The full pipeline expects the HPatches directory at `HPATCHES_ROOT` (default `data/hpatches-sequences-release`); see `code/run_budget_curve.py`.

The scripts accept `Q4_PAIRS`, `Q4_PAIRS_ANMS`, `Q4_PAIRS_MAIN`, `Q4_JOINT`, and `Q4_ARCHIVE` environment variables if the data are stored elsewhere.
