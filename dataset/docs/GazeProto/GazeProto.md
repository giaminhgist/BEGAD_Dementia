# GazeProto: CN vs (MCI+AD) classification with a family-block prototype network

This document describes GazeProto, a small neural network for separating cognitively normal
(CN) sessions from sessions with cognitive impairment (MCI or AD, called *cases* below), and
reports the results of the 30-seed run stored in `output/GazeProto/experiment_11_12_2026/`.
GazeProto is evaluated on the same cohort, features, folds, seeds, threshold rules, metrics
and bootstrap draws as the baseline models in `dataset/docs/baseline/baseline.md`, so its
numbers can be read next to theirs.

Every GazeProto result number below comes from
`output/GazeProto/experiment_11_12_2026/summary_all.csv`, `mmse_contrasts.csv`,
`proto_diagnostics.csv`, `epoch_trace.csv` or the files in `gazeproto/`, rounded to three decimals. Baseline numbers come from
`output/baseline/experiment_08_12_2026/summary_all.csv` and, for the Clinical Baseline,
`output/baseline/experiment_08_12_2026/clinical_baseline/summary.csv`. The paired
contrasts with the baseline `fnn` (Section 8.4) are computed from the two models' stored
`predictions.csv` files with the shared `bootstrap_draws.npz`.

## 1. Purpose

GazeProto tests one design idea on the eye-tracking features: encode each feature *family*
(one feature type measured over the six tasks) separately before mixing, map each session
to a unit-length embedding, and classify a session by its similarity to the mean embedding
of each class (a *prototype*), with a plain linear path on the standardised input features added to the
prototype score. The model is trained with *episodes*: small, balanced training tasks
drawn from the training subjects, in which prototypes are built from one part of the
episode (the support set) and the loss is computed on the rest (the query set).

The question is whether this combined model separates CN from case sessions at least as
well as the baseline models under the same evaluation protocol. No ablation was run
(Section 10), so the results describe the combined model as a whole. They do not show how
much the prototype part or the direct linear part contributes on its own.

## 2. Cohort, label and folds

GazeProto uses the baseline cohort and folds without change (baseline document, Sections 1
and 3).

| Quantity | Value |
|---|---|
| Sessions | 203 |
| Unique subjects | 160 |
| CN sessions (`group_code` 0) | 129 |
| Case sessions (MCI + AD) | 74 (57 MCI, 17 AD) |
| Outer folds × inner folds | 4 × 4 (`StratifiedGroupKFold`, grouped by subject, seed 42) |
| Seeds | 30, from `src/config/seeds.yaml` |

- **Label.** A session is a case (`y = 1`) if its group is MCI or AD and a control
  (`y = 0`) if it is CN. The label is per session.
- **All 203 sessions are used**, including the 7 with `used_in_analysis = False`.
- **Folds.** The committed files `dataset/fold/outer_folds_seed42.csv` and
  `dataset/fold/inner_folds_seed42.csv` are read as they are. No subject appears on both
  sides of any outer or inner split. The same folds are used for every seed, so the seeds
  change only model randomness (initialisation, dropout, episode sampling), not the
  partition.
- **Seeds.** For each seed, every fit draws its PyTorch seed and its episode sampler from
  `numpy.random.SeedSequence([seed, outer_fold, inner_fold + 1])`. PyTorch runs single-threaded with deterministic algorithms.

## 3. Input

The input is the 125 feature columns of `dataset/dementia_features/participant_features.csv`
in the canonical order of `dataset/dementia_features/feature_dictionary.csv` (baseline
document, Section 2). The loader checks that the columns match the dictionary and rejects
infinite values. No diagnosis, MMSE, age or sex column enters the model.

The canonical order gives the input a fixed block structure, which the model uses:

| Columns | Content | Block |
|---|---|---|
| `6f` to `6f + 5`, for `f` = 0, ..., 19 | feature type `f` measured in the six tasks (`KD_demo`, `KD_1`, `KD_2`, `KD_3`, `lukeminen_harj`, `lukeminen_1`) | family block `f` (20 blocks of 6 columns) |
| 120 to 124 | the 5 common features (`total_duration_s`, `total_fixation_count`, `fix_amp_coupling`, `pupil_median_mm`, `kd_card_movement_similarity`) | commons block |

**Preprocessing.** Each fit has its own preprocessing, fitted on that fit's training rows
only: median imputation (a column with no observed value in the training rows is set to 0)
followed by standardisation (`StandardScaler`). Unlike the baseline pipelines, constant
columns are not removed, because the block layout must keep all 125 columns.

## 4. Architecture

In plain words: each family block of six task values is compressed to 4 numbers by its own
small linear layer, the five common features are compressed to 4 numbers, and the 84
numbers are passed through a two-layer network to a 32-dimensional vector. That vector is
scaled to unit length (the *embedding*). A session's score for each class is the cosine
similarity between its embedding and that class's prototype, divided by a temperature. A
linear layer on the 125 standardised features adds a second score, weighted by a learned
factor. The two scores are summed and turned into a probability with a softmax.

| Step | Operation | Output shape (batch `B`) | Parameters |
|---|---|---|---|
| Input | standardised features | `(B, 125)` | — |
| Family blocks | 20 independent `Linear(6, 4)`, block `f` on columns `6f..6f+5` | `(B, 20 × 4)` | 20 × (24 + 4) = 560 |
| Commons block | `Linear(5, 4)` on columns 120..124 | `(B, 4)` | 24 |
| Concatenation | family outputs and commons output | `(B, 84)` | — |
| Trunk layer 1 | `Linear(84, 64)`, ReLU, dropout 0.2 | `(B, 64)` | 5,440 |
| Trunk layer 2 | `Linear(64, 32)`, ReLU | `(B, 32)` | 2,080 |
| Embedding | `z = v / max(‖v‖, 1e-8)`; a vector with norm below 1e-8 becomes the zero vector | `(B, 32)` | — |
| Prototypes | per class: mean of the embeddings of that class's rows, normalised the same way | `(2, 32)` | — |
| Prototype logits | `z · Pᵀ / τ` | `(B, 2)` | — |
| Direct path | `Linear(125, 2)` on the standardised input | `(B, 2)` | 252 |
| Combined logits | `z · Pᵀ / τ + α · direct(x)` | `(B, 2)` | — |
| Probability | softmax; P(case) is the class-1 entry | `(B,)` | — |
| Temperature `τ` | `τ = 0.25 + 0.75 · sigmoid(r_τ)`, bounded to [0.25, 1], initial value 0.3 | scalar | 1 |
| Weight `α` | `α = softplus(r_α)`, positive, initial value 0.5 | scalar | 1 |

The model has 8,358 trainable parameters. The family blocks are separate parameter sets, so
no block sees another block's inputs before the concatenation. Dropout is used only after
the first trunk layer and is off at evaluation. The normalisation is written so that a
zero-length vector gives a zero embedding (or a zero prototype) instead of a division by
zero, and these events are counted (Section 9).

**Where the prototypes come from.** During training, prototypes are built from the
episode's support rows only (Section 5). For validation and test scoring, the model is in
evaluation mode and the two prototypes are built from *all* training rows of the fit that
produced the model. A saved model therefore needs its training rows, which the stored folds
identify, to score new sessions.

## 5. Episodic training

There is one fixed training configuration; no hyperparameter grid is searched. Only the
number of training epochs is chosen inside the cross-validation (Section 6).

**Episodes.** Each episode is a 2-way task with K = 12 support and Q = 16 query sessions per
class, so 2 × (12 + 16) = 56 sessions from 56 different subjects. No subject appears twice
in an episode, neither across the two classes nor across support and query. Each chosen
subject contributes one session, drawn at random from its sessions that carry the label it
is used for.

- **Subjects with both labels.** A subject whose sessions inside the fit's training rows
  include both CN and case sessions (a *mixed* subject, for example a CN-to-MCI converter)
  is used for at most one class in an episode. Subjects are taken first from the pool of
  subjects whose sessions all carry the needed label; mixed subjects only fill a shortfall.
  Inner fits had 89 to 91 training subjects, 1 to 3 of them mixed.
- **Fallback.** If 28 subjects per class cannot be found, the episode is tried at smaller
  sizes, one step at a time: (K, Q) = (12, 15), ..., (12, 4), then (11, 4), ..., (8, 4).
  If none is possible, the episode is dropped. In this run every episode had the full
  size (K = 12, Q = 16); no fallback was used and no episode was dropped (Section 9).

**Loss.** In each episode the prototypes are computed from the support embeddings, and the
loss is the cross-entropy of the combined logits on the query rows, with label smoothing
0.1. The validation cross-entropy used for tie-breaking (Section 6) is not smoothed.

| Setting | Value |
|---|---|
| Episodes per epoch | 20 (one optimiser step per episode) |
| Optimiser | AdamW, learning rate 1e-4, weight decay 1e-3 (all parameters, including `r_τ` and `r_α`) |
| Warm-up | linear, per step, from 1/100 of the learning rate to the full rate over the first 5 epochs (100 steps), then constant |
| Label smoothing | 0.1 (training loss only) |
| Gradient clipping | global norm 5 |
| Epochs | at least 20, at most 200, with the stop rule of Section 6 |

## 6. Nested cross-validation and scoring

For each seed and outer fold, the outer-training rows are split by the four stored inner
folds. The outer-test labels are not read until the test probabilities and thresholds are
fixed.

### 6.1 Shared epoch selection (e*)

The four inner fits are trained *in lockstep*: all four train one epoch, then each is
scored on its own inner validation fold, and so on.

1. After every epoch, the four validation AUCs are averaged.
2. This mean AUC is smoothed with a trailing mean over the last 3 epochs (fewer at the
   start).
3. Training stops at the first epoch that is at least 20 and after which the smoothed curve
   has not strictly improved for 15 epochs, or at epoch 200.
4. The shared epoch e* is the epoch with the highest smoothed mean AUC. Ties go to the epoch
   with the lower mean (unsmoothed) validation cross-entropy, then to the earlier epoch.
5. Each inner model is restored to its state at e*. Its validation probabilities at e*
   become the inner out-of-fold (OOF) probabilities of the outer-training sessions.

The highest smoothed mean AUC is the selection score, reported as *validation AUC*
(Section 7). The same e* is used by all four inner fits of that seed and outer fold.

### 6.2 Test scoring

Each of the four inner models at e* scores the outer-test sessions, using its own
preprocessing and prototypes built from its own inner-training rows. The test probability is
the mean of the four probabilities.

Each session receives exactly one test probability per seed, from the one outer fold in
which it is a test session.

### 6.3 Thresholds

A session is predicted positive when its probability is at or above the threshold. Both
rules of the baseline protocol (baseline document, Section 6) are applied to the inner OOF
probabilities of the outer-training sessions:

- **`constrained` (primary).** The highest Youden's J among thresholds with OOF sensitivity
  at least 0.70 and OOF specificity at least 0.30; ties go to the higher specificity, then
  to the higher threshold. If no threshold meets both floors, the rule falls back to Youden.
- **`youden` (secondary).** The threshold that maximises Youden's J; ties go to the higher
  threshold.

The thresholds come from the inner models' OOF probabilities and are applied to the
ensemble test probabilities. The constrained rule found a threshold
meeting both floors in all 120 seed × fold combinations, so the fallback was never used.

## 7. Metrics and confidence intervals

Metrics, intervals and bootstrap draws are those of the baseline protocol (baseline
document, Section 7):

- Test AUC (pooled over the 203 test predictions per seed), sensitivity, specificity,
  accuracy, PPV and NPV: per seed, then averaged over the 30 seeds.
- Fold-mean AUC: the AUC within each outer test fold, averaged over folds and seeds;
  descriptive, no interval.
- Validation AUC: the selection score of Section 6.1, one value per seed × outer fold
  (120 values), reported with its standard deviation and a nominal 95 % t-interval. For
  GazeProto it is the highest smoothed mean inner AUC. It is identical for the two threshold rules.
- 95 % percentile intervals from the stratified subject-cluster bootstrap with 2,000 draws
  (generator seed 20261202). The stored draws are identical to those of the baseline
  experiment (same subjects, strata and counts), so every interval below uses the same
  resampled subject sets.
- **Paired contrasts with the baseline `fnn`.** In each bootstrap draw, the metric is
  computed per seed for each model on the weighted predictions and averaged over the 30
  seeds; the difference GazeProto minus `fnn` is taken per draw, and the interval is the
  2.5th to 97.5th percentile of these differences. The point value is the difference of the
  observed seed means. *Seed wins* compare the two models seed by seed (the same seed
  number; this pairing is nominal, because the seed drives different random streams in the
  two models, while the folds are identical).
- **Contrast with the Clinical Baseline.** GazeProto's seed-mean AUC on the 186 sessions
  that have an MMSE score, minus the AUC of the rule MMSE ≤ 28 on the same sessions, with
  the interval from the same draws restricted to the 143 subjects of those sessions.

The prevalence of cases is 74 / 203 = 0.365, so a classifier no better than chance would
have PPV 0.365 and NPV 0.635 in this cohort.

## 8. Results

30 seeds × 4 outer folds. Values are means over seeds; brackets give the 95 %
subject-cluster bootstrap interval. AUC, fold-mean AUC and validation AUC do not depend on
the threshold rule.

### 8.1 GazeProto, primary threshold rule (constrained: OOF sensitivity ≥ 0.70, specificity ≥ 0.30)

| Test AUC (pooled) [95 % CI] | Sensitivity [95 % CI] | Specificity [95 % CI] | Accuracy [95 % CI] | PPV [95 % CI] | NPV [95 % CI] | Fold-mean AUC | Validation AUC (SD) |
|---|---|---|---|---|---|---|---|
| 0.718 [0.648, 0.789] | 0.832 [0.744, 0.904] | 0.429 [0.360, 0.502] | 0.576 [0.522, 0.629] | 0.456 [0.413, 0.507] | 0.817 [0.731, 0.894] | 0.732 | 0.695 (0.033) |

### 8.2 GazeProto, secondary threshold rule (Youden)

| Test AUC (pooled) [95 % CI] | Sensitivity [95 % CI] | Specificity [95 % CI] | Accuracy [95 % CI] | PPV [95 % CI] | NPV [95 % CI] | Fold-mean AUC | Validation AUC (SD) |
|---|---|---|---|---|---|---|---|
| 0.718 [0.648, 0.789] | 0.673 [0.589, 0.756] | 0.616 [0.552, 0.679] | 0.637 [0.588, 0.685] | 0.508 [0.455, 0.569] | 0.770 [0.710, 0.825] | 0.732 | 0.695 (0.033) |

The validation AUC has the nominal 95 % t-interval [0.689, 0.701] over the 120 seed × fold
values. Like the baseline validation AUC, it is descriptive only.

### 8.3 Comparison with the baseline models and the Clinical Baseline

Means over seeds; the AUC interval is the 95 % subject-cluster bootstrap interval. The
baseline rows are copied from the baseline `summary_all.csv` (baseline document, Sections
8.1 and 8.2). The Clinical Baseline is a fixed rule (MMSE ≤ 28) evaluated on the 186
sessions with an MMSE score (baseline document, Section 8.5); it has a single operating
point, so the same row applies to both threshold rules.

**Primary threshold rule (constrained).**

| Model | Test AUC (pooled) [95 % CI] | Sensitivity | Specificity | Accuracy | PPV | NPV |
|---|---|---|---|---|---|---|
| GazeProto | 0.718 [0.648, 0.789] | 0.832 | 0.429 | 0.576 | 0.456 | 0.817 |
| `lr` | 0.658 [0.580, 0.741] | 0.689 | 0.558 | 0.606 | 0.472 | 0.758 |
| `svm` | 0.676 [0.605, 0.751] | 0.686 | 0.568 | 0.611 | 0.477 | 0.760 |
| `rf` | 0.687 [0.609, 0.765] | 0.751 | 0.499 | 0.591 | 0.463 | 0.778 |
| `knn` | 0.640 [0.551, 0.725] | 0.703 | 0.473 | 0.557 | 0.433 | 0.735 |
| `kmeans` | 0.642 [0.563, 0.717] | 0.695 | 0.511 | 0.578 | 0.453 | 0.746 |
| `fnn` | 0.692 [0.619, 0.764] | 0.740 | 0.523 | 0.602 | 0.480 | 0.778 |
| Clinical Baseline (MMSE ≤ 28) | 0.700 [0.631, 0.769] | 0.772 | 0.628 | 0.672 | 0.478 | 0.862 |

**Secondary threshold rule (Youden).**

| Model | Test AUC (pooled) [95 % CI] | Sensitivity | Specificity | Accuracy | PPV | NPV |
|---|---|---|---|---|---|---|
| GazeProto | 0.718 [0.648, 0.789] | 0.673 | 0.616 | 0.637 | 0.508 | 0.770 |
| `lr` | 0.658 [0.580, 0.741] | 0.608 | 0.674 | 0.650 | 0.517 | 0.750 |
| `svm` | 0.676 [0.605, 0.751] | 0.674 | 0.579 | 0.614 | 0.479 | 0.756 |
| `rf` | 0.687 [0.609, 0.765] | 0.639 | 0.624 | 0.630 | 0.496 | 0.752 |
| `knn` | 0.640 [0.551, 0.725] | 0.649 | 0.512 | 0.562 | 0.432 | 0.717 |
| `kmeans` | 0.642 [0.563, 0.717] | 0.609 | 0.621 | 0.617 | 0.483 | 0.736 |
| `fnn` | 0.692 [0.619, 0.764] | 0.610 | 0.675 | 0.652 | 0.525 | 0.753 |

The AUC intervals of GazeProto, the six baseline models and the Clinical
Baseline all overlap widely. These marginal intervals alone do not separate any two of
them.

### 8.4 Paired contrasts with the baseline `fnn`

GazeProto minus baseline `fnn`, on the shared bootstrap draws (Section 7).
All 2,000 draws were defined for every row.

| Metric | Threshold rule | GazeProto | `fnn` | Δ (GazeProto − `fnn`) [95 % CI] | Seed wins GazeProto / tie / `fnn` |
|---|---|---|---|---|---|
| AUC | — | 0.718 | 0.692 | +0.026 [+0.003, +0.049] | 24 / 1 / 5 |
| Sensitivity | constrained | 0.832 | 0.740 | +0.092 [+0.060, +0.127] | 25 / 1 / 4 |
| Specificity | constrained | 0.429 | 0.523 | −0.094 [−0.129, −0.060] | 7 / 0 / 23 |
| PPV | constrained | 0.456 | 0.480 | −0.024 [−0.046, −0.003] | 9 / 0 / 21 |
| NPV | constrained | 0.817 | 0.778 | +0.039 [+0.007, +0.071] | 27 / 0 / 3 |
| Sensitivity | Youden | 0.673 | 0.610 | +0.063 [+0.038, +0.090] | 22 / 1 / 7 |
| Specificity | Youden | 0.616 | 0.675 | −0.060 [−0.090, −0.030] | 10 / 0 / 20 |
| PPV | Youden | 0.508 | 0.525 | −0.016 [−0.042, +0.008] | 10 / 0 / 20 |
| NPV | Youden | 0.770 | 0.753 | +0.017 [−0.000, +0.035] | 20 / 1 / 9 |

### 8.5 Contrast with the Clinical Baseline (MMSE ≤ 28)

On the 186 sessions with an MMSE score (143 subjects), with all 2,000 draws defined:

| GazeProto AUC (186 sessions) | MMSE ≤ 28 AUC | Δ (GazeProto − MMSE) [95 % CI] |
|---|---|---|
| 0.695 | 0.700 | −0.005 [−0.100, +0.090] |

The contrast is on AUC and does not depend on the threshold rule.

### 8.6 Reading the results

- **Discrimination.** GazeProto has a pooled test AUC of 0.718
  [0.648, 0.789], the highest point value in Section 8.3. Its interval overlaps those of
  all baseline models and of the Clinical Baseline.
- **Against the baseline `fnn`.** The paired AUC difference is +0.026 [+0.003, +0.049],
  with GazeProto ahead in 24 of 30 seeds.
- **Operating point.** At both threshold rules, GazeProto has higher sensitivity and lower
  specificity than `fnn` (all four intervals exclude zero), and its PPV is lower or not
  clearly different. GazeProto sits at a more sensitive point of the ROC curve. This is a
  difference in operating point, not evidence of better discrimination.
- **Against the Clinical Baseline.** The AUC difference is −0.005 [−0.100, +0.090]: no
  difference can be seen on these data.
- **Constrained rule on test data.** Mean test sensitivity is 0.832, above the 0.70
  floor; mean test specificity is 0.429 (Section 10).

## 9. Training diagnostics

From `proto_diagnostics.csv` (480 inner fits) and
`epoch_trace.csv`.

**Shared epoch e*.** Over the 120 seed × outer-fold combinations:

| Quantity | Value |
|---|---|
| e* range | 6 to 94 |
| e* median (quartiles) | 12.5 (9 to 24) |
| e* ≤ 10 / 11 to 20 / 21 to 49 / ≥ 50 | 45 / 37 / 31 / 7 combinations |
| Stop epoch range (median) | 21 to 98 (27.5) |
| Combinations that reached the 200-epoch cap | 0 |

In 119 of 120 combinations training stopped 15 epochs after e*, as the stop rule implies.
In the remaining one (seed 42, outer fold 3) the smoothed curve had equal maxima at epochs
83 and 94; the stop counter ran from epoch 83 (stop at 98) and the tie-break chose e* = 94
by its lower mean validation cross-entropy. Most selected epochs are early: in 82 of 120
combinations e* is 20 or lower.

**Temperature and weight.** `τ` and `α` barely moved from their initial values (0.3 and 0.5).
Across all 480 fits at the returned state, `τ` is 0.296 to 0.300 and `α` is 0.490 to 0.513;
across every epoch of every fit in the trace, `τ` is 0.295 to 0.300 and `α` is 0.488 to
0.514. In effect the run used a fixed temperature of about 0.3 and a fixed direct-path
weight of about 0.5. `τ` stayed well inside its bounds [0.25, 1], so the bound was never
active.

**Collapse and saturation.**

| Check | Result |
|---|---|
| Episodes at full size (K = 12, Q = 16) | all; 0 fallback episodes, 0 dropped episodes |
| Collapsed (zero-length) embeddings, returned models, over training and validation rows | 0 in all 480 fits |
| Zero prototypes, returned models | 0 in all 480 fits |
| Collapsed embeddings, cumulative over all training episodes and evaluation passes | non-zero in 11 of 480 fits, at most a fraction of 6.0e-5 |
| Zero prototypes, cumulative over training | 0 |
| Test probability range | 0.028 to 0.979 |
| Inner OOF probability range | 0.004 to 0.997 |

No probability is exactly 0 or 1, and the embeddings did not collapse in the returned models.

**Thresholds on OOF and on test data.** Means over the 120 seed × fold thresholds (OOF) and
over the 30 seeds (test):

| Rule | OOF sensitivity | OOF specificity | Test sensitivity | Test specificity |
|---|---|---|---|---|
| constrained | 0.766 | 0.541 | 0.832 | 0.429 |
| Youden | 0.663 | 0.675 | 0.673 | 0.616 |

## 10. Limitations

1. **No ablation.** No run removed the prototype path or the direct path, or replaced the
   family blocks with a plain input layer. The results are about the combined model. They
   do not show whether the prototypes, the family blocks or the direct linear path carry
   the discrimination. Because `τ` and `α` stayed at their initial values (Section 9), the
   balance between the two paths was effectively set by the initialisation, not learned.
2. **Operating point rather than discrimination.** Against `fnn`, GazeProto's thresholds
   give higher sensitivity and lower specificity at both rules, with lower or similar PPV.
   This reflects a different position on the ROC curve.
3. **Specificity drops from OOF to test under the constrained rule.** The threshold meets
   both floors on the inner OOF data (mean OOF specificity 0.541), but mean test
   specificity is 0.429, while test sensitivity is higher than on OOF. The OOF operating
   points are therefore not achieved on test data and should not be reported as such.
4. **Seeds do not resample the folds.** All seeds use the same outer and inner folds, and
   the bootstrap holds the fitted predictions fixed. The intervals reflect which subjects
   were sampled, not variability from re-splitting or from training the models again. Seed wins pair seeds by
   number only.
5. **Validation AUC is a selection score.** It is the maximum of a smoothed curve over
   epochs, computed on the outer-training data, and is not an independent estimate. Its
   t-interval treats 120 correlated values as independent. It is
   lower than the pooled test AUC. One possible reason is that the validation score comes
   from single inner models, while the test score averages four.
6. **Pooled and fold-mean AUC differ.** Fold-mean AUC is higher than pooled AUC
   (0.732 vs 0.718). Fold-mean AUC has no confidence interval.
7. **Cohort and label choices.** These are the baseline choices: the 7
   `used_in_analysis = False` sessions are included, MCI and AD are merged into one class,
   and the cohort is small (74 case sessions from 61 subjects), so the intervals are wide.
   PPV and NPV hold for a case prevalence of 0.365 only.

## 11. Running GazeProto

All commands run from the repository root.

```bash
# Full run: all seeds in src/config/seeds.yaml, summary and MMSE contrasts
PYTHONPATH=src:src/GazeProto uv run python -m GazeProto.run --config src/GazeProto/config.yaml

# Smoke run: first 2 seeds, 50 bootstrap draws
PYTHONPATH=src:src/GazeProto uv run python -m GazeProto.run --config src/GazeProto/config.yaml --smoke

# Explicit experiment directory name
PYTHONPATH=src:src/GazeProto uv run python -m GazeProto.run --config src/GazeProto/config.yaml --exp-name my_run

# Tests
uv run pytest src/GazeProto/tests
```

The default experiment directory is `output/GazeProto/experiment_<DD_MM_YYYY>`. An existing
directory is never overwritten. `summary_all.csv` and `mmse_contrasts.csv` are written only
for the full protocol: seeds from `seeds_file`, all outer folds and no epoch cap. A run
with `--seeds` (seed override) or with the development flags `--outer-folds` or
`--max-epochs` writes the raw outputs only. `--output-root` changes the output directory. The runner reuses the baseline package
(`src/baseline/`) for data loading, folds, threshold rules, metrics and bootstrap.

**Configuration.** `src/GazeProto/config.yaml` holds the data, dictionary and fold paths,
the cohort mapping, the threshold rules and floors, the bootstrap settings, the Clinical
Baseline settings used for the MMSE contrast, and the `gazeproto:` block (architecture,
temperature and `α` initial values and bounds, episode sizes and fallback limits, and
training settings). The seed list is shared with the baseline in `src/config/seeds.yaml`.

## 12. Output layout

```
output/GazeProto/experiment_11_12_2026/
├── config.yaml            # copy of the config; seeds_file points to the seeds.yaml below
├── seeds.yaml             # the seeds actually run (30)
├── run_meta.json          # seed source, seeds, smoke/full flags, CLI overrides
├── bootstrap_draws.npz    # subject-cluster draw counts (2000 × 160), identical to the baseline draws
├── summary_all.csv        # 16 rows (same columns as the baseline, plus n_seeds)
├── mmse_contrasts.csv     # GazeProto AUC − MMSE ≤ 28 AUC on the 186 MMSE sessions (2 rows)
├── proto_diagnostics.csv  # one row per fit: 480 inner fits (Section 9)
├── epoch_trace.csv        # one row per fit and epoch: loss, val AUC/CE, mean and smoothed AUC, lr, τ, α
├── gazeproto/             # inner-ensemble scoring
│   ├── predictions.csv      # seed, outer_fold, threshold_variant, session_id, subject_id,
│   │                        # y_true, prob, threshold, y_pred, threshold_feasible (12,180 rows)
│   ├── thresholds.csv       # per seed × fold × rule: threshold, OOF sen/spec/J, feasibility (240 rows)
│   ├── best_params.csv      # per seed × fold: lr, weight decay, e*, stop epoch, fold AUCs at e*,
│   │                        # smoothed best AUC (= val_auc) (120 rows)
│   ├── metrics_per_seed.csv # per seed × rule: auc, acc, sen, spec, ppv, npv (60 rows)
│   ├── summary.csv          # 16 rows: 8 metrics × 2 rules
│   └── selection/oof.csv    # inner OOF probabilities used for the thresholds (18,270 rows)
└── models/seed_<S>/outer_<K>/
    └── inner_0.pt ... inner_3.pt  # inner models at e*
```

Each `.pt` file holds the model `state_dict`, the preprocessing statistics (imputation
medians, scaler means and scales), the learning rate, weight decay, number of epochs (e*),
`τ` and `α`; there are 480 files over 30 seeds. To score new sessions, a model also needs
its training rows to build the prototypes (Section 4).
