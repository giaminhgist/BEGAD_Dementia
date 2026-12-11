# BEGAD Dementia

Eye-tracking feature extraction and baseline classification for the BEGAD cohort:
CN vs (MCI + AD) from participant-level features.

## Contents

- `src/dementia_features/` — 125-column feature catalogue and extraction; all I/O paths live in `features.yaml`.
- `src/baseline/` — nested subject-grouped 4x4 cross-validation baseline over six model families
  (lr, svm, rf, knn, kmeans, fnn) with 30 seeds; shared seed list in `src/config/seeds.yaml`.
- `src/GazeProto/` — family-block prototype network with a direct linear path for
  CN vs (MCI + AD), trained with episodic prototype learning over the shared folds;
  package `GazeProto`, `config.yaml` and tests.
- `dataset/` — preprocessed sessions (`preprocessed_dataset/`), participant features
  (`dementia_features/`), shared folds (`fold/`) and the baseline protocol/results write-up
  (`docs/baseline/baseline.md`).
- `dataset/docs/GazeProto/GazeProto.md` — GazeProto protocol and results write-up.
- `output/baseline/experiment_08_12_2026/` — full 30-seed x 6-model run: predictions, fitted
  models, per-seed metrics and pooled `summary_all.csv`.
- `output/GazeProto/experiment_11_12_2026/` — full 30-seed GazeProto run: predictions
  (`gazeproto/`), per-seed metrics, pooled `summary_all.csv`, MMSE
  contrasts and diagnostics.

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

# GazeProto experiment
PYTHONPATH=src:src/GazeProto uv run python -m GazeProto.run --config src/GazeProto/config.yaml

# Predict with a fitted bundle
uv run begad-predict --artifact <bundle.joblib> --input <participant_features.csv>

# Tests
uv run pytest

# GazeProto tests
uv run pytest src/GazeProto/tests
```

Reported results and their caveats are in `dataset/docs/baseline/baseline.md` and
`dataset/docs/GazeProto/GazeProto.md`.
