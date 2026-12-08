# dementia_features

Standalone, faithful port of the CN/MCI gaze feature extractor to the CN/MCI/AD cohort.
The 125-column catalogue is defined entirely by `features.yaml`: 20 task families emitted for all
six tasks (120 columns) plus 5 common features.

## Run

From the project root (`BEGAD_Dementia/`):

```bash
uv run python src/dementia_features/features.py
```

Inputs and outputs are read from the `io:` section of `features.yaml`:

- `participants`: `dataset/preprocessed_dataset/participants.csv`
- `file_dir`: `dataset/preprocessed_dataset/file`
- `output_dir`: the configured output directory (`io.output_dir` in `features.yaml`)

Relative paths resolve against the project root. CLI overrides are available:
`--config`, `--out`, `--participants`, `--file-dir`.

The run writes, under `output_dir`:

- `participant_features.csv` — one row per session: 6 metadata columns + 125 feature columns
- `feature_dictionary.csv` — one row per feature (125 rows)

## Tests

```bash
uv run pytest src/dementia_features/tests -q
```

## Independence

The package reads only the `io:` paths declared in `features.yaml` (or CLI overrides) and writes
only to the configured output directory. It has no dependency on the agent framework's metadata
or on any external/sibling code tree; everything needed is under `src/dementia_features/`.
