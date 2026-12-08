# BEGAD Dementia

Eye-tracking feature extraction and baseline classification for the BEGAD cohort:
CN vs (MCI + AD) from participant-level features.

## Contents

- `src/dementia_features/` — 125-column feature catalogue and extraction; all I/O paths live in `features.yaml`.
- `src/baseline/` — nested subject-grouped 4x4 cross-validation baseline over six model families
  (lr, svm, rf, knn, kmeans, fnn) with 30 seeds; shared seed list in `src/config/seeds.yaml`.
- `dataset/` — preprocessed sessions (`preprocessed_dataset/`), participant features
  (`dementia_features/`), shared folds (`fold/`) and the protocol/results write-up
  (`docs/baseline/baseline.md`).
- `output/baseline/experiment_08_12_2026/` — full 30-seed x 6-model run: predictions, fitted
  models, per-seed metrics and pooled `summary_all.csv`.

## Setup

```bash
uv sync
```

## Usage

```bash
# Feature extraction
uv run python -m dementia_features.features --config src/dementia_features/features.yaml

# Baseline experiment
uv run begad-baseline --config src/baseline/config.yaml

# Predict with a fitted bundle
uv run begad-predict --artifact <bundle.joblib> --input <participant_features.csv>

# Tests
uv run pytest
```

Reported results and their caveats are in `dataset/docs/baseline/baseline.md`.
