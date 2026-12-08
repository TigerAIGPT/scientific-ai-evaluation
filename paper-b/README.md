# Paper B — Spatial leakage in mineral-prospectivity evaluation

## Layout

- `build_samples.py` — builds the sample table (`data/samples.npz`,
  `data/frame_stats.json`) from the raw benchmark archive.
- `run_experiment.py` — the main experiment: one fixed random forest
  (300 trees, `min_samples_leaf=2`) and one fixed feature stack, evaluated
  under random 5-fold CV and spatial block protocols (10/25/50 km blocks,
  plus 25 km blocks with a 10 km training-exclusion buffer). Training budget
  is held constant across protocols; evaluation is always on the complete
  held-out fold at natural prevalence (741,238 cells, 203 positives).
- `run_seed.py` — reruns the experiment under a different master seed and
  saves the output as `results_seed<seed>.json`.
- `make_figure.py` — the paper's Figure 1 from `results.json`.
- `data_notes.md` — data provenance: how the benchmark was selected, its
  license, and how the sample table is constructed.

## Data

The benchmark is third-party data and is **not included** in this release:
Heidari, E. et al. (2025), Zenodo record 15080948,
DOI [10.5281/zenodo.15080948](https://doi.org/10.5281/zenodo.15080948),
CC-BY-4.0. Download the archive from Zenodo, unpack it as `data/lachlan/`
inside this folder, then run `build_samples.py` to regenerate
`data/samples.npz`. (`run_experiment.py` reads `data/samples.npz` and
writes its `results.json` into this folder.)

## How to run

```bash
pip install numpy scipy scikit-learn matplotlib   # + rasterio pyshp for build_samples.py
python build_samples.py        # only if rebuilding the sample table from raw data
python run_experiment.py       # seed 20261207 -> results.json (this folder)
python run_seed.py 20261208    # -> results_seed20261208.json
python run_seed.py 20261209    # -> results_seed20261209.json
python make_figure.py
```

Each full seed evaluates 5 protocols × 5 folds and takes roughly 25–30
minutes on one core.

## Seeds and results

The paper's headline numbers are three-seed means (fold-mean per seed, then
mean ± SD across seeds) for seeds **20261207, 20261208, 20261209**.
`results/` holds all three per-seed outputs (`results.json` is the
seed-20261207 run, identical to `results_seed20261207.json`).
