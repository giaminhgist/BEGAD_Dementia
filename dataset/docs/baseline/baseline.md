# Baseline: CN vs (MCI+AD) classification from eye-tracking features

This document gives the baseline protocol for separating cognitively normal (CN) sessions
from sessions with cognitive impairment (MCI or AD, called *cases* below) and reports the
results of the 30-seed run stored in `output/baseline/experiment_08_12_2026/`. Every result number
below comes from `output/baseline/experiment_08_12_2026/summary_all.csv`, rounded to three
decimals, except the Clinical Baseline numbers (Section 8.5), which come from
`output/baseline/experiment_08_12_2026/clinical_baseline/summary.csv`.

Six model families are evaluated with the same nested, subject-grouped cross-validation
(4 outer and 4 inner folds):
logistic regression (`lr`), a support vector machine (`svm`), a random forest (`rf`),
k-nearest neighbours (`knn`), a k-means cluster classifier (`kmeans`) and a small
feed-forward neural network (`fnn`).

## 1. Cohort

Source: `dataset/dementia_features/participant_features.csv`, one row per recording
session.

| Quantity | Value |
|---|---|
| Sessions | 203 |
| Unique subjects | 160 |
| Baseline / follow-up sessions | 160 / 43 |
| CN sessions (`group_code` 0) | 129 |
| MCI sessions (`group_code` 1) | 57 |
| AD sessions (`group_code` 2) | 17 |
| Case sessions (MCI + AD) | 74 |

**Label.** The task is binary. A session is a *case* (`y = 1`) when its diagnosis group is
MCI or AD, and a *control* (`y = 0`) when it is CN. MCI and AD are merged into one positive
class; the models never see the distinction between them. The label is assigned per
session, so a subject's label can differ between visits. Four subjects change group across
visits: three go from CN to MCI and one from MCI to AD.

**All 203 sessions are used.** The table has a column `used_in_analysis`, and 7 sessions
have `used_in_analysis = False`. This flag is *not* used as a filter: those 7 sessions are
included in folds, training and evaluation, as in the earlier CN vs MCI reference protocol.
They are BEG-117, BEG-137, BEGCO-006 and BEGCO-012 (CN) and BEG-140, BEG-154 and
BEGMCI-003 (MCI).

**Subjects as the unit of independence.** Follow-up sessions of the same subject are not
independent. Folds keep all sessions of a subject on one side of every split, and the
confidence intervals resample subjects, not sessions.

## 2. Features

Source: the 125 feature columns of `participant_features.csv` (the six metadata columns
`session_id`, `subject_id`, `visit`, `group`, `group_code` and `used_in_analysis` are
excluded). The dictionary `dataset/dementia_features/feature_dictionary.csv` gives each
feature's family, formula, unit, minimum number of events and missing-value rule. The
loader checks that the feature columns equal the dictionary names in the same order and
rejects infinite values.

- **120 task features**: 20 feature types, each computed for six tasks (`KD_demo`,
  `KD_1`, `KD_2`, `KD_3`, `lukeminen_harj`, `lukeminen_1`). The types cover fixation
  counts and durations, saccade counts and amplitudes, scanpath length, entropy, geometry
  and recurrence, regressions and revisits, gaze dispersion, task duration, and
  King-Devick-specific quadrant and row measures.
- **5 common features**: `total_duration_s`, `total_fixation_count`, `fix_amp_coupling`,
  `pupil_median_mm` and `kd_card_movement_similarity`.

Features are computed per session from gaze events only; no diagnosis, MMSE, age or sex
column enters the feature set. The table has 143 missing cells. They are left missing in
the input and imputed inside each model pipeline, from training rows only (Section 4).

## 3. Cross-validation folds

The folds are fixed, shared by all models and seeds, and stored in `dataset/fold/`:

- `outer_folds_seed42.csv`: one row per session (`session_id, subject_id, y, outer_fold`),
  203 rows;
- `inner_folds_seed42.csv`: one row per session per outer fold that trains on it
  (`session_id, subject_id, y, outer_fold, inner_fold`), 3 × 203 = 609 rows;
- `fold_meta.yaml`: splitter, seed and counts.

**Design.** Nested cross-validation with 4 outer and 4 inner folds. Both levels use
`StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42)`, stratified on the
session label and grouped by `subject_id`. The outer splitter runs on all 203 sessions.
The inner splitter is rerun, with the same settings, inside the training part of each
outer fold.

| Outer fold | Test sessions | Test case sessions | Test subjects |
|---|---|---|---|
| 0 | 50 | 18 | 40 |
| 1 | 51 | 19 | 40 |
| 2 | 51 | 19 | 40 |
| 3 | 51 | 18 | 40 |

Properties checked on the stored files: the outer test folds partition the 203 sessions
exactly once; no subject appears on both sides of any outer or inner split; every split
contains both classes; and the case rate is 0.353 to 0.373 per outer test fold and 0.351
to 0.385 per inner fold.

The same folds are used for every seed. The seeds therefore change model randomness only
(initialisation, bootstrap sampling inside the forest, k-means starts, calibration and
early-stopping splits), not the outer or inner partition.

To regenerate the fold files (this overwrites the files in `dataset/fold/`):

```bash
uv run python -m baseline.make_folds
```

## 4. Models

Every model is a scikit-learn pipeline whose preprocessing is fitted on its training rows
only. The standard preprocessing is median imputation, removal of constant columns
(`VarianceThreshold(0)`) and standardisation (`StandardScaler`).

| Model | Preprocessing | Estimator and fixed settings |
|---|---|---|
| `lr` | impute, drop constant, scale | `LogisticRegression`, solver `liblinear`, `class_weight=balanced`, `max_iter=2000` |
| `svm` | impute, drop constant, scale (refitted inside each calibration fold) | `SVC`, `class_weight=balanced`, probabilities from sigmoid (Platt) calibration over 4 subject-grouped folds of its training data, averaged over the 4 calibrated copies |
| `rf` | impute, drop constant (no scaling) | `RandomForestClassifier`, 125 trees, `min_samples_leaf=3`, `class_weight=balanced` |
| `knn` | impute, drop constant, scale | `KNeighborsClassifier` |
| `kmeans` | impute, drop constant, scale | k-means (`n_init=10`) on the features; P(case) for a session is the smoothed case rate of its assigned training cluster, (cases + 1) / (sessions + 2) |
| `fnn` | impute, drop constant, scale (fitted after removing the early-stopping holdout) | PyTorch MLP with ReLU and dropout, `BCEWithLogitsLoss` with `pos_weight = n_CN / n_case`, AdamW, batch size 32; early stopping (patience 20, at most 300 epochs) on a subject-grouped holdout of about 20 % of its training data, restoring the best epoch; if no valid holdout exists, a fixed 100 epochs |

`svm` and `fnn` receive subject IDs during fitting, so their calibration folds and
early-stopping holdout are also subject-disjoint.

**Seeds.** The seed is passed as `random_state` to every estimator that accepts one
(`lr`, `svm`, `rf`, `kmeans`, `fnn`; for `fnn` it also seeds PyTorch, NumPy and Python's
`random`). No part of the `knn` pipeline uses the seed.

## 5. Hyperparameter tuning

For each model, seed and outer fold, an exhaustive grid search is run on the outer-training
rows with the four stored inner splits (`GridSearchCV`, scoring ROC AUC, `refit=False`).
The configuration with the highest mean inner AUC is selected.

| Model | Grid | Configurations |
|---|---|---|
| `lr` | `C` ∈ {0.01, 0.1, 1, 10}; `l1_ratio` ∈ {0.0, 1.0} (L2 or L1 penalty) | 8 |
| `svm` | RBF kernel: `C` ∈ {0.1, 1, 10}, `gamma` ∈ {scale, 0.01, 0.001}; linear kernel: `C` ∈ {0.01, 0.1, 1} | 12 |
| `rf` | `max_depth` ∈ {3, None}; `max_features` ∈ {sqrt, 0.3} | 4 |
| `knn` | `n_neighbors` ∈ {3, 5, 7, 11, 15}; `weights` ∈ {uniform, distance} | 10 |
| `kmeans` | `n_clusters` ∈ {2, 3, 4, 6, 8} | 5 |
| `fnn` | hidden layers ∈ {[16], [32, 16]}; dropout ∈ {0.2, 0.5}; weight decay ∈ {1e-4, 1e-2}; learning rate 1e-3 | 8 |

After selection, the chosen configuration is refitted on each inner-training split to
produce one out-of-fold (OOF) probability for every outer-training session. These inner
OOF probabilities are used only for threshold selection (Section 6). Finally, the chosen
configuration is fitted on the full outer-training set and predicts the outer-test
sessions. Each session therefore receives exactly one test probability per seed, from the
one outer fold in which it is a test session.

## 6. Threshold selection

A session is predicted positive when its probability is at or above the threshold. Two
threshold rules are computed, both from the inner OOF probabilities of the outer-training
set. The outer-test data are never used to choose a threshold.

- **`youden` (secondary).** The threshold that maximises Youden's J = sensitivity +
  specificity − 1 over all observed OOF probability values. Ties go to the higher
  threshold. If the best J is not positive, the threshold is set just above the highest
  probability, so no session is predicted positive.
- **`constrained` (primary).** The threshold with the highest J among thresholds whose
  inner OOF sensitivity is at least 0.70 and inner OOF specificity is at least 0.30. Ties
  go to the higher specificity, then to the higher threshold. The sensitivity floor
  favours detecting impairment; the specificity floor prevents the trivial "flag everyone"
  threshold. If no threshold meets both floors, the rule falls back to the unconstrained
  Youden threshold and the fold is marked `threshold_feasible = False`.

The floors hold on the inner OOF data at selection time. They are not guaranteed on the
outer test sessions.

Across the 120 seed × fold combinations per model, the fallback was needed only for
`kmeans`, in 11 of its 120 constrained thresholds. In those folds the `kmeans` constrained
threshold equals its Youden threshold.

## 7. Metrics

All test metrics are computed from the outer-test predictions. Each seed has 203 test
predictions per threshold variant, one per session.

- **Test AUC (pooled, `test_auc`).** For each seed, the ROC AUC of the 203 pooled outer-test
  probabilities. The reported value is the mean over the 30 seeds.
- **Sensitivity, specificity, accuracy (`test_sen`, `test_spec`, `test_acc`).** For each
  seed, computed from the 203 thresholded predictions: sensitivity = correctly flagged
  case sessions / 74; specificity = correctly cleared CN sessions / 129; accuracy =
  correct sessions / 203. The reported value is the mean over seeds.
- **Positive and negative predictive value (`test_ppv`, `test_npv`).** For each seed,
  computed from the same 203 thresholded predictions: PPV = correctly flagged case
  sessions / all sessions predicted positive; NPV = correctly cleared CN sessions / all
  sessions predicted negative. The reported value is the mean over seeds. Unlike
  sensitivity and specificity, PPV and NPV depend on the case prevalence, which is
  74 / 203 = 0.365 in this cohort; a classifier no better than chance would have PPV 0.365
  and NPV 0.635 here. At the lower prevalence of a screening population, the same
  sensitivity and specificity would give a lower PPV and a higher NPV, so the values below
  do not transfer directly to other settings.
- **Fold-mean AUC (`test_auc_foldmean`).** For each seed, the AUC within each of the 4
  outer test folds, averaged over folds, then averaged over seeds. It is descriptive and
  has **no confidence interval**. Pooled AUC ranks sessions across folds whose models
  differ, so the two can differ.
- **Validation AUC (`val_auc`).** The best mean inner-CV AUC from the grid search, one
  value per seed × outer fold (120 values). Reported with its standard deviation and a
  nominal 95 % t-interval. It is the score that the tuning maximised (Section 5); see also Section 11, item 7.

**Confidence intervals for test metrics.** 95 % percentile intervals from a stratified
subject-cluster bootstrap with 2,000 draws (generator seed 20261202):

1. Subjects are resampled with replacement within two strata: the 99 subjects who are CN
   in every session and the 61 subjects with at least one MCI or AD session. Stratum sizes
   are the same in every draw.
2. Each drawn subject contributes all of its sessions, weighted by the number of times it
   was drawn.
3. In each draw, the metric is recomputed for each seed on the weighted predictions (AUC as
   a weighted Mann-Whitney statistic), then averaged over seeds.
4. The interval is the 2.5th to 97.5th percentile of these seed-means.

The draws are generated once per experiment and shared by all models and both variants.
The bootstrap holds the fitted predictions fixed. It does not refit models or redraw the
folds, so the intervals do not include refitting or split variability.

## 8. Results

30 seeds × 4 outer folds × 6 models, both threshold variants. Values are means over seeds;
brackets give the 95 % subject-cluster bootstrap interval.

AUC does not depend on the threshold, so `test_auc`, its interval and the fold-mean AUC
are identical in the two variants. Validation AUC is also identical, because thresholds
are chosen after tuning.

### 8.1 Primary variant: constrained threshold (OOF sensitivity ≥ 0.70, specificity ≥ 0.30)

| Model | Test AUC (pooled) [95 % CI] | Sensitivity [95 % CI] | Specificity [95 % CI] | Accuracy [95 % CI] | PPV [95 % CI] | NPV [95 % CI] | Fold-mean AUC | Validation AUC (SD) |
|---|---|---|---|---|---|---|---|---|
| `lr` | 0.658 [0.580, 0.741] | 0.689 [0.581, 0.795] | 0.558 [0.476, 0.647] | 0.606 [0.541, 0.677] | 0.472 [0.410, 0.545] | 0.758 [0.685, 0.835] | 0.684 | 0.732 (0.028) |
| `svm` | 0.676 [0.605, 0.751] | 0.686 [0.589, 0.780] | 0.568 [0.488, 0.653] | 0.611 [0.552, 0.673] | 0.477 [0.419, 0.547] | 0.760 [0.691, 0.828] | 0.682 | 0.731 (0.015) |
| `rf` | 0.687 [0.609, 0.765] | 0.751 [0.653, 0.847] | 0.499 [0.423, 0.582] | 0.591 [0.530, 0.655] | 0.463 [0.409, 0.523] | 0.778 [0.700, 0.856] | 0.697 | 0.709 (0.027) |
| `knn` | 0.640 [0.551, 0.725] | 0.703 [0.583, 0.814] | 0.473 [0.378, 0.567] | 0.557 [0.483, 0.631] | 0.433 [0.370, 0.500] | 0.735 [0.646, 0.825] | 0.643 | 0.672 (0.010) |
| `kmeans` | 0.642 [0.563, 0.717] | 0.695 [0.600, 0.789] | 0.511 [0.439, 0.580] | 0.578 [0.518, 0.633] | 0.453 [0.399, 0.512] | 0.746 [0.670, 0.820] | 0.641 | 0.661 (0.024) |
| `fnn` | 0.692 [0.619, 0.764] | 0.740 [0.649, 0.824] | 0.523 [0.459, 0.590] | 0.602 [0.551, 0.654] | 0.480 [0.429, 0.536] | 0.778 [0.707, 0.846] | 0.716 | 0.706 (0.032) |

### 8.2 Secondary variant: Youden threshold

| Model | Test AUC (pooled) [95 % CI] | Sensitivity [95 % CI] | Specificity [95 % CI] | Accuracy [95 % CI] | PPV [95 % CI] | NPV [95 % CI] | Fold-mean AUC | Validation AUC (SD) |
|---|---|---|---|---|---|---|---|---|
| `lr` | 0.658 [0.580, 0.741] | 0.608 [0.493, 0.722] | 0.674 [0.588, 0.758] | 0.650 [0.585, 0.719] | 0.517 [0.443, 0.607] | 0.750 [0.686, 0.817] | 0.684 | 0.732 (0.028) |
| `svm` | 0.676 [0.605, 0.751] | 0.674 [0.577, 0.769] | 0.579 [0.501, 0.664] | 0.614 [0.553, 0.676] | 0.479 [0.421, 0.550] | 0.756 [0.690, 0.824] | 0.682 | 0.731 (0.015) |
| `rf` | 0.687 [0.609, 0.765] | 0.639 [0.532, 0.746] | 0.624 [0.549, 0.698] | 0.630 [0.568, 0.692] | 0.496 [0.432, 0.570] | 0.752 [0.682, 0.815] | 0.697 | 0.709 (0.027) |
| `knn` | 0.640 [0.551, 0.725] | 0.649 [0.534, 0.763] | 0.512 [0.417, 0.605] | 0.562 [0.485, 0.635] | 0.432 [0.362, 0.505] | 0.717 [0.635, 0.800] | 0.643 | 0.672 (0.010) |
| `kmeans` | 0.642 [0.563, 0.717] | 0.609 [0.502, 0.713] | 0.621 [0.549, 0.694] | 0.617 [0.556, 0.676] | 0.483 [0.417, 0.554] | 0.736 [0.667, 0.802] | 0.641 | 0.661 (0.024) |
| `fnn` | 0.692 [0.619, 0.764] | 0.610 [0.518, 0.700] | 0.675 [0.613, 0.738] | 0.652 [0.600, 0.701] | 0.525 [0.463, 0.593] | 0.753 [0.697, 0.806] | 0.716 | 0.706 (0.032) |

### 8.3 Validation AUC intervals

Nominal 95 % t-intervals over the 120 seed × fold values (n = 120). They describe the spread
of the tuning scores and are not test-set intervals.

| Model | Validation AUC | Nominal 95 % t-interval |
|---|---|---|
| `lr` | 0.732 | [0.727, 0.737] |
| `svm` | 0.731 | [0.728, 0.734] |
| `rf` | 0.709 | [0.704, 0.714] |
| `knn` | 0.672 | [0.670, 0.673] |
| `kmeans` | 0.661 | [0.657, 0.665] |
| `fnn` | 0.706 | [0.700, 0.712] |

### 8.4 Reading the results

- Pooled test AUC ranges from 0.640 (`knn`) to 0.692 (`fnn`). All six intervals overlap
  widely; together they span 0.551 to 0.765. The data do not support ranking the models.
- Under the primary constrained rule, mean test sensitivity is 0.686 to 0.751, and
  specificity is 0.473 to 0.568. Three models (`lr`, `svm`, `kmeans`) have mean test
  sensitivity slightly below 0.70. The floor was enforced on the inner OOF data only.
- Compared with Youden, the constrained rule raises sensitivity and lowers specificity and
  accuracy for every model, as expected from the sensitivity floor.
- Across models and both variants, mean PPV is 0.432 to 0.525 and mean NPV is 0.717 to
  0.778, against chance levels of 0.365 and 0.635 at this cohort's prevalence (Section 7).
  These values hold for a case prevalence of 0.365 only.

### 8.5 Clinical Baseline

The Clinical Baseline is a fixed rule on the Mini-Mental State Examination (MMSE) score. It
uses no eye-tracking features. A session is predicted impaired (`y_pred = 1`) if its MMSE
is ≤ 28, and CN (`y_pred = 0`) otherwise. The cut-off of 28 is the MMSE cut-off for CN vs
MCI reported by Atiya S, Aschebrook-Kilfoy B, Konda S and the Alzheimer's Disease
Neuroimaging Initiative, "Comparative methods for determining MoCA, MMSE, and CDR cut-offs
in Alzheimer's disease: insights from the ADNI study", *Alzheimer's & Dementia: Diagnosis,
Assessment & Disease Monitoring*, 2026, doi:10.1002/dad2.70291.

- **Input.** The MMSE score is taken from `dataset/preprocessed_dataset/participants.csv`
  and joined to the sessions on `session_id`.
- **No fitting.** The rule has no parameters to learn, so there is no cross-validation, no
  tuning, no threshold selection and no seeds.
- **Sessions.** The rule is evaluated on the 186 sessions that have an MMSE score: 129 CN
  sessions and 57 case sessions.
- **Metrics.** Defined as in Section 7, on these 186 sessions: sensitivity = correctly
  flagged case sessions / 57; specificity = correctly cleared CN sessions / 129; accuracy =
  correct sessions / 186. The binary prediction is also the score, so the ROC curve has a
  single operating point and AUC = (sensitivity + specificity) / 2.
- **Confidence intervals.** 95 % percentile intervals from the same subject-cluster
  bootstrap draws as the models (Section 7), restricted to the subjects with at least one
  evaluated session.

| Rule | AUC [95 % CI] | Sensitivity [95 % CI] | Specificity [95 % CI] | Accuracy [95 % CI] | PPV [95 % CI] | NPV [95 % CI] |
|---|---|---|---|---|---|---|
| MMSE ≤ 28 | 0.700 [0.631, 0.769] | 0.772 [0.672, 0.870] | 0.628 [0.544, 0.714] | 0.672 [0.602, 0.741] | 0.478 [0.396, 0.565] | 0.862 [0.798, 0.923] |

## 9. Running the baseline

All commands run from the repository root.

```bash
# Full run: all enabled models, all seeds in src/config/seeds.yaml
uv run python -m baseline.run

# Subsets and options
uv run python -m baseline.run --models lr fnn          # only these models
uv run python -m baseline.run --seeds 0 42             # override the seed list
uv run python -m baseline.run --smoke                  # first 2 seeds, reduced grids, 50 bootstrap draws
uv run python -m baseline.run --exp-name my_run        # explicit experiment directory name

# Apply one fitted bundle to a feature CSV (default: the primary threshold)
uv run python -m baseline.predict --artifact output/baseline/<experiment>/lr/models/lr_seed0_fold0.joblib \
    --input dataset/dementia_features/participant_features.csv --output predictions.csv

# Clinical Baseline (MMSE ≤ 28, Section 8.5) on an existing experiment's bootstrap draws
uv run python -m baseline.clinical --experiment output/baseline/experiment_08_12_2026

# Tests
uv run pytest src/baseline/tests -q
```

The default experiment directory is `output/baseline/experiment_<DD_MM_YYYY>`. An
existing directory is never overwritten; use `--exp-name` for a second run on the same
day. `baseline.clinical` reads `bootstrap_draws.npz` from the given experiment and writes
its three files to `<experiment>/clinical_baseline/`, replacing any earlier ones. Its
settings (MMSE source file and column, cut-off, rule, output subdirectory) are in the
`clinical_baseline:` block of `src/baseline/config.yaml`.

**Configuration.** `src/baseline/config.yaml` holds the data, dictionary and fold paths,
the cohort mapping, threshold variants and floors, bootstrap settings, and each model's
`enabled` flag, fixed parameters and grid. The seed list lives in `src/config/seeds.yaml`
so other model families can share it.

- **Change seeds.** Edit the `seeds:` list in `src/config/seeds.yaml`. Its length is the
  number of seeds. The list must be non-empty, and seeds must be unique integers in
  [0, 2^32 - 1].
- **Remove a model.** Set `enabled: false` in its block under `models:` (or pass
  `--models` with the ones to keep).
- **Change a grid or fixed setting.** Edit the model's `grid` or `params` block.
- **Add a model.** Write a builder that returns a pipeline whose classifier step is named
  `clf`, register it in `BUILDERS` in `src/baseline/models.py`, and add a block under
  `models:` in the config. For its weights to appear in `weights/*.npz`, add a branch for
  it in `src/baseline/export.py`; otherwise the `.npz` file is empty, but the joblib bundle
  is still complete.
- **Change threshold floors or the primary variant.** Edit the `threshold:` block.

The original run took about 15 minutes on a 6-CPU machine.

## 10. Output layout

```
output/baseline/experiment_08_12_2026/
├── config.yaml            # copy of the config; seeds_file points to the seeds.yaml below
├── seeds.yaml             # the seeds actually run (30)
├── bootstrap_draws.npz    # subject-cluster draw counts (2000 × 160), shared by all models
├── summary_all.csv        # all models: 6 × 16 rows
├── clinical_baseline/     # Clinical Baseline, MMSE ≤ 28 (Section 8.5)
│   ├── predictions.csv      # same columns as the models' predictions.csv; one row per
│   │                        # session with an MMSE score (186 rows)
│   ├── metrics_per_seed.csv # one row: auc, acc, sen, spec, ppv, npv
│   └── summary.csv          # 7 rows: the test metrics above plus test_auc_foldmean; no val_auc
└── <model>/               # lr, svm, rf, knn, kmeans, fnn
    ├── predictions.csv      # seed, outer_fold, threshold_variant, session_id, subject_id,
    │                        # y_true, prob, threshold, y_pred, threshold_feasible (12,180 rows)
    ├── thresholds.csv       # per seed × fold × variant: rule, floors, threshold, OOF sen/spec/J,
    │                        # feasibility, primary flag (240 rows)
    ├── best_params.csv      # per seed × fold: selected configuration and val_auc (120 rows)
    ├── metrics_per_seed.csv # per seed × variant: auc, acc, sen, spec, ppv, npv (60 rows)
    ├── summary.csv          # 16 rows: 8 metrics × 2 variants
    ├── models/<model>_seed<S>_fold<K>.joblib    # fitted pipeline, thresholds, feature names (120)
    └── weights/<model>_seed<S>_fold<K>.npz/.json # learned arrays + metadata; fnn also .pt (120 each)
```

`summary_all.csv` columns: `model`, `threshold_variant`, `metric` (`test_auc`, `test_acc`,
`test_sen`, `test_spec`, `test_ppv`, `test_npv`, `test_auc_foldmean`, `val_auc`), `mean`, `ci_low`, `ci_high`,
`ci_method` (`subject_cluster_bootstrap_seedmean_stratified`, `descriptive_no_ci` or
`t_nominal_descriptive`), `n_val_values` and `val_auc_sd` (filled for `val_auc` only),
and `primary`.

The joblib bundle is the canonical artifact for reuse. The weight files are for
inspection and transfer.

## 11. Limitations

1. **The models are not separated.** The test-AUC intervals of all six models overlap
   widely (together 0.551 to 0.765). The differences between mean AUCs (at most 0.052) are
   small relative to the interval widths. No formal model comparison test was run, so no
   model can be called better than another on these data.
2. **`knn` has a single effective fit.** No part of the `knn` pipeline uses the seed and
   the folds are fixed, so its predicted probabilities are identical in all 30 seeds for
   every session. Its 30-seed mean and interval are those of a single fit.
3. **`lr` varies little across seeds.** Its predicted probabilities change across seeds
   for only 51 of the 203 sessions. The other four models (`svm`, `rf`, `kmeans`, `fnn`)
   vary for all 203 sessions.
4. **Seeds do not resample the folds.** All seeds use the same outer and inner folds, and
   the bootstrap holds the fitted predictions fixed. The intervals reflect which subjects
   were sampled, not variability from re-splitting or refitting.
5. **Pooled and fold-mean AUC differ.** Pooled test AUC is lower than fold-mean AUC for 5
   of 6 models (`lr` by 0.027, `fnn` 0.024, `rf` 0.010, `svm` 0.006, `knn` 0.002; differences computed from unrounded values). For
   `kmeans` the two are effectively equal (0.642 pooled vs 0.641 fold-mean). Pooling ranks
   sessions scored by four different fitted models, whose probability scales need not
   agree, so a lower pooled value is plausible. Fold-mean AUC has no confidence interval.
6. **AUC is threshold-free.** Test AUC, fold-mean AUC and validation AUC are identical
   under the two threshold variants; only sensitivity, specificity, accuracy, PPV and NPV
   differ.
7. **Validation AUC is not an independent estimate.** It is the score maximised during
   tuning, on data from the same outer-training sets, so it is expected to be optimistic. For
   every model it is higher than the pooled test AUC. Its t-interval treats 120 overlapping, correlated
   values as independent and is only descriptive.
8. **The `kmeans` constrained rule sometimes falls back.** In 11 of 120 seed × fold
   combinations no threshold met both floors on the inner OOF data, and the Youden
   threshold was used instead. All other models met the floors in every fold.
9. **The floors are not test guarantees.** The 0.70 sensitivity floor holds on the inner
   OOF data. Mean test sensitivity under the constrained rule is below 0.70 for `lr`,
   `svm` and `kmeans`.
10. **Parity was checked on the reference cohort, not on these numbers.** This pipeline
    was validated by running it on the earlier CN vs MCI reference cohort with its folds and
    comparing with the reference outputs. Logistic regression and k-means matched exactly
    (predictions, thresholds, selected parameters and metrics); at one seed, `svm`, `rf`
    and `knn` also matched exactly and `fnn` matched to within 1e-7 in probability. This
    confirms the code, not the numbers above: no external reference exists for the
    CN vs (MCI+AD) results.
11. **Cohort and label choices.** The 7 `used_in_analysis = False` sessions are included.
    MCI and AD are merged into one class, so the results do not show how well MCI alone,
    or AD alone, is separated from CN. The cohort is small (74 case sessions from 61
    subjects), so the intervals are wide.
